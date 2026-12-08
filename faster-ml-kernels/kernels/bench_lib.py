"""
Benchmark + roofline library for matmul kernels on the L40S.

Timing methodology (the fair, GPU-only comparison):
  - CUDA-graph capture of K back-to-back launches, replayed R times, timed with
    CUDA events. This removes Python dispatch overhead and measures pure
    steady-state GPU throughput. It is the *conservative* choice: it does not
    give our kernel any Python-launch advantage over cuBLAS.
  - We also expose an eager (event-timed) path for sanity / launch-overhead view.

Everything is measured, nothing assumed. Peak FLOPS and peak bandwidth are
measured empirically on this GPU so %-of-roofline is honest.
"""
import torch, time, statistics, math

DEV = "cuda"

def _sync():
    torch.cuda.synchronize()

def bench_graph(fn, warmup=10, graph_batch=16, reps=50):
    """Time `fn` (a no-arg closure doing one op) via CUDA graph.
    Returns mean ms per single fn() call."""
    # warmup on a side stream (required before capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    _sync()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(graph_batch):
            fn()
    _sync()
    # time replays
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # warm the graph
    for _ in range(3):
        g.replay()
    _sync()
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    _sync()
    ms_total = start.elapsed_time(end)
    return ms_total / (reps * graph_batch)

def bench_eager(fn, warmup=25, iters=100):
    """Eager back-to-back event timing (includes Python dispatch). ms per call."""
    for _ in range(warmup):
        fn()
    _sync()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    _sync()
    return start.elapsed_time(end) / iters

def best_ms(fn, mode="graph", trials=3, **kw):
    """Run the chosen timer `trials` times, return the min (most stable)."""
    f = bench_graph if mode == "graph" else bench_eager
    vals = [f(fn, **kw) for _ in range(trials)]
    return min(vals)

# ---- roofline ----
DT_BYTES = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2,
            torch.int8: 1, torch.int32: 4}

def flops(B, M, N, K):
    return 2.0 * B * M * N * K

def min_bytes(B, M, N, K, dt_in, dt_out=None):
    bi = DT_BYTES[dt_in]
    bo = DT_BYTES[dt_out] if dt_out else bi
    # read A (B*M*K), read B (B*K*N), write C (B*M*N)
    return (B * M * K + B * K * N) * bi + (B * M * N) * bo

def tflops(B, M, N, K, ms):
    return flops(B, M, N, K) / (ms * 1e-3) / 1e12

def gbps(B, M, N, K, ms, dt_in, dt_out=None):
    return min_bytes(B, M, N, K, dt_in, dt_out) / (ms * 1e-3) / 1e9

# ---- measured peaks (cached) ----
_PEAKS = {}

def measure_peaks():
    """Empirically measure peak compute (per dtype) and peak memory bandwidth."""
    global _PEAKS
    if _PEAKS:
        return _PEAKS
    peaks = {}
    # peak compute: large square matmul per dtype
    for dt, name in [(torch.float32, "fp32"), (torch.float16, "fp16"),
                     (torch.bfloat16, "bf16")]:
        n = 8192
        a = torch.randn(n, n, device=DEV, dtype=dt)
        b = torch.randn(n, n, device=DEV, dtype=dt)
        ms = best_ms(lambda: torch.matmul(a, b), mode="graph",
                     graph_batch=4, reps=10)
        peaks[name] = tflops(1, n, n, n, ms)
        del a, b
    # tf32 path (fp32 inputs with allow_tf32)
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    n = 8192
    a = torch.randn(n, n, device=DEV, dtype=torch.float32)
    b = torch.randn(n, n, device=DEV, dtype=torch.float32)
    ms = best_ms(lambda: torch.matmul(a, b), mode="graph", graph_batch=4, reps=10)
    peaks["tf32"] = tflops(1, n, n, n, ms)
    torch.backends.cuda.matmul.allow_tf32 = old
    del a, b
    # peak bandwidth: large contiguous copy
    nbytes = 1 << 28  # 256 MB
    x = torch.empty(nbytes // 4, device=DEV, dtype=torch.float32)
    y = torch.empty_like(x)
    ms = best_ms(lambda: y.copy_(x), mode="graph", graph_batch=8, reps=20)
    # copy moves 2*nbytes (read+write)
    peaks["bw_gbps"] = 2 * nbytes / (ms * 1e-3) / 1e9
    del x, y
    torch.cuda.empty_cache()
    _PEAKS = peaks
    return peaks

if __name__ == "__main__":
    torch.manual_seed(0)
    p = measure_peaks()
    print("Measured peaks on", torch.cuda.get_device_name(0))
    for k, v in p.items():
        unit = "GB/s" if "bw" in k else "TFLOPS"
        print(f"  {k:8s}: {v:8.1f} {unit}")
