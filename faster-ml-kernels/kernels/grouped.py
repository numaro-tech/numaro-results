"""
Grouped GEMM for MoE-style routed matmul: tokens are grouped by expert (sorted),
each group multiplied by that expert's weight. One fused Triton launch replaces
the per-expert python loop of cuBLAS calls (no per-expert launch overhead, full
occupancy across all groups at once).

  X: (T, K)  tokens, contiguous, sorted by expert
  W: (E, K, N) per-expert weights
  group_sizes: (E,) int, sum == T
  -> Y: (T, N),  Y[i] = X[i] @ W[expert(i)]

API is split so the (host) tile-table build is OFF the timed/captured path:
  tiles = build_tiles(group_sizes_cpu, BLOCK_M)   # once per routing
  Y = grouped_matmul(X, W, tiles)                 # pure GPU launch (graph-safe)
"""
import torch, triton
import triton.language as tl

def _cfgs():
    raw = [(64, 32, 4, 3), (128, 32, 4, 4), (256, 64, 8, 4),
           (128, 64, 8, 3), (64, 64, 4, 3), (256, 32, 8, 4)]
    return [triton.Config({'BLOCK_N': b, 'BLOCK_K': c},
                          num_warps=w, num_stages=s) for b, c, w, s in raw]

@triton.autotune(configs=_cfgs(), key=['N', 'K'])
@triton.jit
def _grouped_kernel(X, W, Y, tile_g, tile_m0, tile_mend, N, K,
                    sxm, sxk, swe, swk, swn, sym, syn,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    g = tl.load(tile_g + pid_m)
    m0 = tl.load(tile_m0 + pid_m)
    mend = tl.load(tile_mend + pid_m)
    rm = m0 + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m_mask = rm < mend
    Wg = W + g * swe
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k0 * BLOCK_K + rk
        a = tl.load(X + rm[:, None] * sxm + kk[None, :] * sxk,
                    mask=m_mask[:, None] & (kk[None, :] < K), other=0.0)
        b = tl.load(Wg + kk[:, None] * swk + rn[None, :] * swn,
                    mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b, allow_tf32=False)
    tl.store(Y + rm[:, None] * sym + rn[None, :] * syn, acc.to(Y.dtype.element_ty),
             mask=m_mask[:, None] & (rn[None, :] < N))

def build_tiles(group_sizes_cpu, BLOCK_M, device):
    """Host-side: map fixed-size m-tiles to (expert, row-start, row-end).
    group_sizes_cpu: a python list / cpu tensor of E ints."""
    gs = list(group_sizes_cpu)
    tg, tm0, tme = [], [], []
    base = 0
    for g, m in enumerate(gs):
        m = int(m); t = 0
        while t < m:
            tg.append(g); tm0.append(base + t); tme.append(base + min(t + BLOCK_M, m))
            t += BLOCK_M
        base += m
    return (torch.tensor(tg, device=device, dtype=torch.int32),
            torch.tensor(tm0, device=device, dtype=torch.int32),
            torch.tensor(tme, device=device, dtype=torch.int32), BLOCK_M)

def grouped_matmul(X, W, tiles):
    """Pure GPU launch (graph-safe). tiles from build_tiles()."""
    T, K = X.shape
    E, K2, N = W.shape
    tg, tm0, tme, BLOCK_M = tiles
    Y = torch.empty((T, N), device=X.device, dtype=X.dtype)
    grid = lambda meta: (tg.numel(), triton.cdiv(N, meta['BLOCK_N']))
    _grouped_kernel[grid](X, W, Y, tg, tm0, tme, N, K,
                          X.stride(0), X.stride(1),
                          W.stride(0), W.stride(1), W.stride(2),
                          Y.stride(0), Y.stride(1), BLOCK_M=BLOCK_M)
    return Y

def grouped_matmul_loop(X, W, starts, sizes):
    """cuBLAS baseline: per-expert python loop. starts/sizes are python ints
    (precomputed; no device sync) so it is also CUDA-graph capturable."""
    E, K, N = W.shape
    Y = torch.empty((X.shape[0], N), device=X.device, dtype=X.dtype)
    for g in range(E):
        s, m = starts[g], sizes[g]
        if m:
            Y[s:s + m] = torch.matmul(X[s:s + m], W[g])
    return Y
