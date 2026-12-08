"""
solution.py -- faster low-bit matmul kernels for LLM inference (L40S, Triton).

Two kernels, each targeting a regime where the production PyTorch low-bit path is
weak or absent (measured in results/):

  (1) int8_matmul(a_i8[M,K], b_i8[K,N]) -> int32[M,N]
      BIT-EXACT W8A8.  torch._int_mm REFUSES M<=16 ("self.size(0) needs to be
      greater than 16"), so int8 decode / small-batch has NO production CUDA
      kernel.  Ours runs at all M and is bit-exact (int32 accumulation of int8*int8
      is order-independent: |a*b|<=127*127, sum over K<2^31 for K<~133k).

  (2) w4a16_matmul(A_bf16[M,K], qweight, scale, zero, gs) -> bf16[M,N]
      W4A16 group-quant dequant-fused matmul (GPTQ/AWQ-style).  Competes with
      torch._weight_int4pack_mm (tinygemm).  Memory-bound at decode: reads 0.5
      byte/weight vs fp16's 2 -> up to 4x less HBM traffic.

Packing helpers are NOT in the timed path (done once at load/quantization time).
"""
import torch
import triton
import triton.language as tl


# =====================================================================================
# (1) BIT-EXACT INT8 W8A8
# =====================================================================================
def _int8_configs():
    # Curated for the memory-bound decode/skinny regime: large BLOCK_N (reuse the
    # tiny A across many output cols), BLOCK_K 64/128, a couple of warp/stage choices.
    specs = [
        (64, 64, 4, 3), (128, 64, 4, 4), (128, 128, 4, 4), (128, 64, 8, 3),
        (256, 64, 8, 4), (256, 128, 8, 4), (256, 64, 4, 3), (128, 256, 8, 4),
    ]
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
            for (bn, bk, w, s) in specs]


@triton.autotune(configs=_int8_configs(), key=["M", "N", "K"])
@triton.jit
def _int8_mm_kernel(A, B, C, M, N, K,
                    sam, sak, sbk, sbn, scm, scn,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptr = A + rm[:, None] * sam + rk[None, :] * sak
    b_ptr = B + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        kmask = (k0 + rk) < K
        a = tl.load(a_ptr, mask=(rm[:, None] < M) & kmask[None, :], other=0)
        b = tl.load(b_ptr, mask=kmask[:, None] & (rn[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptr += BLOCK_K * sak
        b_ptr += BLOCK_K * sbk
    c_ptr = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def int8_matmul(a, b, BLOCK_M=None):
    """Bit-exact int8 a[M,K] @ b[K,N] -> int32[M,N]. b is [K,N] (like _int_mm)."""
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=torch.int32)
    bm = BLOCK_M if BLOCK_M is not None else (16 if M <= 16 else 32 if M <= 32 else 64)
    grid = lambda meta: (triton.cdiv(M, bm), triton.cdiv(N, meta["BLOCK_N"]))
    _int8_mm_kernel[grid](a, b, c, M, N, K,
                          a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                          c.stride(0), c.stride(1), BLOCK_M=bm)
    return c


# =====================================================================================
# (2) W4A16 group-quant dequant-fused matmul
# =====================================================================================
def pack_w4a16(q_nk, gs, scale_gn=None, zero_gn=None):
    """q_nk[N,K] uint4 in [0,15] -> packed Wp[K, N//2] uint8 (two N-adjacent nibbles
    per byte; N is the inner/fast dim for coalesced [BLOCK_K,BLOCK_N] loads).
    Returns (Wp, scale[K//gs,N] bf16, zero[K//gs,N] bf16)."""
    N, K = q_nk.shape
    assert N % 2 == 0
    qt = q_nk.t().contiguous().to(torch.int32)         # [K, N]
    lo = qt[:, 0::2] & 0xF
    hi = qt[:, 1::2] & 0xF
    Wp = (lo | (hi << 4)).to(torch.uint8).contiguous() # [K, N//2]
    if scale_gn is None:
        scale_gn = torch.ones(K // gs, N, device=q_nk.device, dtype=torch.bfloat16)
    if zero_gn is None:
        zero_gn = torch.zeros(K // gs, N, device=q_nk.device, dtype=torch.bfloat16)
    return Wp, scale_gn.contiguous(), zero_gn.contiguous()


def _w4_configs():
    # BLOCK_K <= group size (so scale/zero are constant within a K-tile -> loaded
    # once as [BLOCK_N], not redundantly per element). gs>=64 in practice.
    specs = [
        (64, 32, 4, 3), (128, 32, 4, 4), (128, 64, 4, 4), (128, 64, 8, 3),
        (256, 64, 8, 4), (256, 32, 8, 4), (64, 64, 4, 3), (128, 64, 8, 4),
    ]
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
            for (bn, bk, w, s) in specs]


@triton.autotune(configs=_w4_configs(), key=["M", "N", "K", "GS"])
@triton.jit
def _w4a16_kernel(A, Wp, SC, ZE, C, M, N, K, GS,
                  sam, sak, swk, swn, ssg, ssn, scm, scn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)            # output columns [BLOCK_N]
    rk = tl.arange(0, BLOCK_K)
    # packed byte column index: column n lives in byte n//2, nibble (n%2)
    rn_byte = rn // 2
    rn_hi = (rn % 2) == 1
    nmask = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a_ptr = A + rm[:, None] * sam + rk[None, :] * sak
    w_ptr = Wp + rk[:, None] * swk + rn_byte[None, :] * swn
    for k0 in range(0, K, BLOCK_K):
        kmask = (k0 + rk) < K
        a = tl.load(a_ptr, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        byte = tl.load(w_ptr, mask=kmask[:, None] & nmask[None, :], other=0).to(tl.int32)
        nib = tl.where(rn_hi[None, :], (byte >> 4) & 0xF, byte & 0xF)   # [BK,BN] int4
        g = k0 // GS                                       # one group per tile (BK<=GS)
        sc = tl.load(SC + g * ssg + rn * ssn, mask=nmask, other=0.0).to(tl.float32)  # [BN]
        ze = tl.load(ZE + g * ssg + rn * ssn, mask=nmask, other=0.0).to(tl.float32)  # [BN]
        w = (nib.to(tl.float32) - 8.0) * sc[None, :] + ze[None, :]      # dequant [BK,BN]
        acc += tl.dot(a, w.to(tl.bfloat16), out_dtype=tl.float32)
        a_ptr += BLOCK_K * sak
        w_ptr += BLOCK_K * swk
    c_ptr = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def w4a16_matmul(A, Wp, scale, zero, gs, N=None, BLOCK_M=None):
    """A[M,K] bf16 @ dequant(W4) -> bf16[M,N].  Wp[K,N//2] uint8, scale/zero[K//gs,N]."""
    M, K = A.shape
    if N is None:
        N = Wp.shape[1] * 2
    c = torch.empty((M, N), device=A.device, dtype=torch.bfloat16)
    bm = BLOCK_M if BLOCK_M is not None else (16 if M <= 16 else 32 if M <= 32 else 64)
    grid = lambda meta: (triton.cdiv(M, bm), triton.cdiv(N, meta["BLOCK_N"]))
    _w4a16_kernel[grid](A, Wp, scale, zero, c, M, N, K, gs,
                        A.stride(0), A.stride(1), Wp.stride(0), Wp.stride(1),
                        scale.stride(0), scale.stride(1), c.stride(0), c.stride(1),
                        BLOCK_M=bm)
    return c


# convenience wrapper matching correctness_quant.check_w4a16 signature
def w4a16_from_qsz(A, q_nk, scale_gn, zero_gn, gs):
    Wp, sc, ze = pack_w4a16(q_nk, gs, scale_gn, zero_gn)
    return w4a16_matmul(A, Wp, sc, ze, gs, N=q_nk.shape[0])


# =====================================================================================
# (3) W8A16 weight-only int8 (symmetric per-channel) -- dequant-fused
#     No production CUDA kernel exists: torch._weight_int8pack_mm is CPU-ONLY on this
#     build, so the only CUDA fallback is dequant(int8->bf16)+cuBLAS or plain fp16.
# =====================================================================================
def _w8_configs():
    specs = [
        (64, 64, 4, 3), (128, 64, 4, 4), (128, 128, 4, 4), (128, 64, 8, 3),
        (256, 64, 8, 4), (256, 128, 8, 4), (256, 64, 4, 3), (128, 256, 8, 4),
    ]
    return [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
            for (bn, bk, w, s) in specs]


@triton.autotune(configs=_w8_configs(), key=["M", "N", "K"])
@triton.jit
def _w8a16_kernel(A, W, SC, C, M, N, K,
                  sam, sak, swk, swn, scm, scn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    sc = tl.load(SC + rn, mask=rn < N, other=0.0).to(tl.float32)        # per-channel
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a_ptr = A + rm[:, None] * sam + rk[None, :] * sak
    w_ptr = W + rk[:, None] * swk + rn[None, :] * swn                    # W is [K,N] int8
    for k0 in range(0, K, BLOCK_K):
        kmask = (k0 + rk) < K
        a = tl.load(a_ptr, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        q = tl.load(w_ptr, mask=kmask[:, None] & (rn[None, :] < N), other=0).to(tl.float32)
        w = (q * sc[None, :]).to(tl.bfloat16)                           # dequant q*scale
        acc += tl.dot(a, w, out_dtype=tl.float32)
        a_ptr += BLOCK_K * sak
        w_ptr += BLOCK_K * swk
    c_ptr = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptr, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def w8a16_matmul(A, W_kn, scale_n, N=None, BLOCK_M=None):
    """A[M,K] bf16 @ (q_int8[K,N]*scale[N]) -> bf16[M,N].  W_kn is [K,N] int8."""
    M, K = A.shape
    if N is None:
        N = W_kn.shape[1]
    c = torch.empty((M, N), device=A.device, dtype=torch.bfloat16)
    bm = BLOCK_M if BLOCK_M is not None else (16 if M <= 16 else 32 if M <= 32 else 64)
    grid = lambda meta: (triton.cdiv(M, bm), triton.cdiv(N, meta["BLOCK_N"]))
    _w8a16_kernel[grid](A, W_kn, scale_n, c, M, N, K,
                        A.stride(0), A.stride(1), W_kn.stride(0), W_kn.stride(1),
                        c.stride(0), c.stride(1), BLOCK_M=bm)
    return c


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from correctness_quant import check_int8, check_w4a16, report
    print("== int8 bit-exact (incl. M<=16 that _int_mm refuses) ==")
    for M in (1, 2, 4, 8, 16, 32, 64, 128):
        r = check_int8(int8_matmul, M, 4096, 4096, layout="KN")
        print(" ", report(r)); assert r["ok"], r
    print("== w4a16 dequant tolerance ==")
    for M in (1, 8, 16, 64):
        for gs in (128, 64):
            r = check_w4a16(w4a16_from_qsz, M, 4096, 4096, gs=gs)
            print(" ", report(r)); assert r["ok"], r
    print("ALL CORRECTNESS PASS")
