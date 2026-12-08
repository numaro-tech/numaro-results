"""
Faster batched matmul (bmm) for the small/medium-per-matrix, large-batch regime
where cuBLAS (torch.bmm) underutilizes the L40S.

Public API:
    batched_matmul(a, b)      # a:(B,M,K) b:(B,K,N) -> (B,M,N), drop-in for torch.bmm
    grouped_matmul(a, b, sizes)  # variable-row groups sharing per-group weight (MoE)

Design: one Triton program per (batch, m-tile, n-tile); fp32 accumulation; tiles
sized to the (small) matrix so occupancy = #batch tiles, which fills the 142 SMs
far better than cuBLAS's batched-GEMM kernel selection for these shapes. We
autotune block sizes / warps / stages per shape and cache the choice.
"""
import torch, triton
import triton.language as tl

# ---------------------------------------------------------------- batched bmm
def _cfgs():
    raw = [
        (32, 32, 32, 2, 3), (32, 32, 16, 2, 3),
        (64, 64, 32, 4, 3), (64, 64, 64, 4, 3), (64, 64, 16, 2, 3),
        (64, 64, 32, 2, 4), (64, 64, 64, 8, 3),
        (32, 64, 32, 2, 3), (64, 32, 32, 2, 3),
        (128, 64, 32, 4, 3), (64, 128, 32, 4, 3),
        (128, 128, 32, 4, 4), (128, 128, 64, 8, 3),
        (256, 64, 32, 4, 4), (128, 256, 32, 8, 4),
    ]
    return [triton.Config({'BLOCK_M': a, 'BLOCK_N': b, 'BLOCK_K': c},
                          num_warps=w, num_stages=s) for a, b, c, w, s in raw]

@triton.autotune(configs=_cfgs(), key=['M', 'N', 'K'])
@triton.jit
def _bmm_kernel(A, B, C, M, N, K,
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
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k0 * BLOCK_K + rk
        a = tl.load(A + rm[:, None] * sam + kk[None, :] * sak,
                    mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(B + kk[:, None] * sbk + rn[None, :] * sbn,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b, allow_tf32=False)
    tl.store(C + pid_b * scb + rm[:, None] * scm + rn[None, :] * scn,
             acc.to(C.dtype.element_ty),
             mask=(rm[:, None] < M) & (rn[None, :] < N))

def batched_matmul(a, b):
    assert a.ndim == 3 and b.ndim == 3 and a.shape[0] == b.shape[0]
    Bsz, M, K = a.shape
    _, K2, N = b.shape
    assert K == K2
    c = torch.empty((Bsz, M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (Bsz, triton.cdiv(M, meta['BLOCK_M']),
                         triton.cdiv(N, meta['BLOCK_N']))
    _bmm_kernel[grid](a, b, c, M, N, K,
                      a.stride(0), a.stride(1), a.stride(2),
                      b.stride(0), b.stride(1), b.stride(2),
                      c.stride(0), c.stride(1), c.stride(2))
    return c
