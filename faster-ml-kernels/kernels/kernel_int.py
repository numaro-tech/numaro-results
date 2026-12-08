"""Bit-exact int8 batched matmul (int8 x int8 -> int32) via Triton IMMA.
Integer tensor-core accumulation is exact (no rounding), so the result is
bit-for-bit equal to the true integer product provided no int32 overflow
(|sum| <= K*127*127; safe for K up to ~131072)."""
import torch, triton
import triton.language as tl

def _cfgs():
    # int8 IMMA needs BLOCK_K>=32 and block dims>=32 ("small blocks not supported")
    raw = [(32, 32, 32, 2, 3), (64, 64, 32, 4, 3), (64, 64, 64, 4, 3),
           (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 128, 32, 4, 4),
           (128, 128, 64, 8, 3), (64, 64, 128, 4, 3)]
    return [triton.Config({'BLOCK_M': a, 'BLOCK_N': b, 'BLOCK_K': c},
                          num_warps=w, num_stages=s) for a, b, c, w, s in raw]

@triton.autotune(configs=_cfgs(), key=['M', 'N', 'K'])
@triton.jit
def _bmm_int8(A, B, C, M, N, K,
             sab, sam, sak, sbb, sbk, sbn, scb, scm, scn,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    A += pid_b * sab
    B += pid_b * sbb
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k0 * BLOCK_K + rk
        a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak,
                    mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(B + kk[:, None] * sbk + rn[None, :] * sbn,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
    tl.store(C + pid_b * scb + rm[:, None] * scm + rn[None, :] * scn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))

def batched_matmul_int8(a, b):
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    Bsz, M, K = a.shape
    _, K2, N = b.shape
    c = torch.empty((Bsz, M, N), device=a.device, dtype=torch.int32)
    grid = lambda meta: (Bsz, triton.cdiv(M, meta['BLOCK_M']),
                         triton.cdiv(N, meta['BLOCK_N']))
    _bmm_int8[grid](a, b, c, M, N, K,
                    a.stride(0), a.stride(1), a.stride(2),
                    b.stride(0), b.stride(1), b.stride(2),
                    c.stride(0), c.stride(1), c.stride(2))
    return c
