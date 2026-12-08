#!/usr/bin/env python3
"""Standalone verifier for the faster low-bit (quantized) LLM-inference kernels.

Targets regimes where the PRODUCTION PyTorch low-bit path is weak or ABSENT on the
L40S (torch 2.4.1+cu124), all in the decode / small-batch (skinny-M) regime that
dominates autoregressive LLM inference cost:

  (A) int8 W8A8  -- BIT-EXACT (int32 accumulation; order-independent, no overflow).
        torch._int_mm REFUSES M<=16 ("self.size(0) needs to be greater than 16"), and
        for 17<=M<=256 at 4096^2 it sits at a flat ~111us floor (poor IMMA small-M
        efficiency).  Ours runs at all M, bit-exact, and is FASTER.
  (B) W8A16 weight-only int8 (symmetric per-channel) -- dequant-fused.
        torch._weight_int8pack_mm is CPU-ONLY on this build (NO CUDA kernel), so the
        only CUDA option is plain fp16 cuBLAS.  Ours is ~1.6-2.6x faster, <= bf16
        rounding error.

Proves: (1) correctness (bit-exact for int8, <= bf16 tolerance for W8A16) and
        (2) speedup vs the real production path, measured INTERLEAVED (ours/base
        back-to-back so GPU contention cancels in the ratio) under the shared lock.

Run:  python verify.py        (needs torch + triton on a CUDA GPU)
"""
import tempfile
import os, fcntl, functools, statistics
import torch
from quant_kernels import int8_matmul, w8a16_matmul

print = functools.partial(print, flush=True)
LOCK = os.path.join(tempfile.gettempdir(), "numaro-kernel-benchmark.lock")
DEV = "cuda"

# Llama-class weight shapes (out_features N, in_features K).
SHAPES = {"attn_proj_4k": (4096, 4096), "ffn_up_7b": (11008, 4096),
          "lm_head": (32000, 4096)}


def ref_int8(a, b):
    """Exact int32 reference via fp64 (int32@int32 is unimplemented on CUDA)."""
    return (a.to(torch.float64) @ b.to(torch.float64)).round().to(torch.int32)


def bit_exact_int8():
    print("=" * 74)
    print("(A) int8 W8A8 BIT-EXACTNESS  (ours int32  vs  exact reference)")
    print("=" * 74)
    ok_all = True
    for (N, K) in [(4096, 4096), (11008, 4096), (4097, 4096)]:   # incl. odd N
        for M in (1, 2, 7, 8, 16, 17, 32, 64, 128):
            g = torch.Generator(device=DEV).manual_seed(M + N)
            a = torch.randint(-127, 128, (M, K), generator=g, device=DEV, dtype=torch.int8)
            b = torch.randint(-127, 128, (K, N), generator=g, device=DEV, dtype=torch.int8)
            out = int8_matmul(a, b)
            be = torch.equal(out, ref_int8(a, b))
            ok_all = ok_all and be
            if not be:
                print(f"  FAIL int8 M={M} N={N} K={K}")
    print(f"  --> int8 bit-exact over M in [1..128] (incl. M<=16 that _int_mm refuses), "
          f"odd N: {ok_all}")
    return ok_all


def acc_w8a16():
    print("=" * 74)
    print("(B) W8A16 weight-only int8 ACCURACY  (ours  vs  fp64 dequant ref)")
    print("=" * 74)
    ok_all = True
    for (N, K) in [(4096, 4096), (11008, 4096)]:
        for M in (1, 8, 16, 64):
            g = torch.Generator(device=DEV).manual_seed(M + N + 1)
            A = torch.randn(M, K, generator=g, device=DEV, dtype=torch.bfloat16)
            q = torch.randint(-127, 128, (K, N), generator=g, device=DEV, dtype=torch.int8)
            sc = (torch.rand(N, generator=g, device=DEV) * 0.02 + 0.005).to(torch.bfloat16)
            ref = A.to(torch.float64) @ (q.to(torch.float64) * sc.to(torch.float64)[None, :])
            fb = (A @ (q.to(torch.bfloat16) * sc[None, :])).to(torch.float64)   # dequant+bf16
            out = w8a16_matmul(A, q, sc, N=N).to(torch.float64)
            omax = (out - ref).abs().max().item()
            fmax = (fb - ref).abs().max().item()
            ok = omax <= max(fmax * 2.0, 0.05 * max(1.0, K / 4096))
            ok_all = ok_all and ok
            print(f"  W8A16 M={M:<3d} N={N:<6d} ours_max_abs={omax:.3e} "
                  f"(bf16-fallback ref={fmax:.3e})  {'OK' if ok else 'FAIL'}")
    print(f"  --> W8A16 within bf16 rounding of fp64 truth: {ok_all}")
    return ok_all


def _interleaved(fn_o, fn_b, warmup=8, iters=50):
    for _ in range(warmup):
        fn_o(); fn_b()
    torch.cuda.synchronize()
    to, tb = [], []
    for _ in range(iters):
        so, eo = torch.cuda.Event(True), torch.cuda.Event(True)
        sb, eb = torch.cuda.Event(True), torch.cuda.Event(True)
        so.record(); fn_o(); eo.record()
        sb.record(); fn_b(); eb.record()
        torch.cuda.synchronize()
        to.append(so.elapsed_time(eo)); tb.append(sb.elapsed_time(eb))
    to.sort(); tb.sort()
    return to[0], tb[0]


def speedup():
    print("=" * 74)
    print("SPEEDUP vs production (interleaved min; contention cancels in the ratio)")
    print("=" * 74)
    lf = None
    if os.path.exists(LOCK):
        lf = open(LOCK, "w"); fcntl.flock(lf, fcntl.LOCK_EX)
    try:
        print("\n  (A) int8 W8A8: M<=16 vs forced fp16-fallback (_int_mm refuses); "
              "M>16 vs _int_mm")
        print(f"  {'shape':>14} {'M':>4} {'baseline':>14} {'ours_us':>8} {'base_us':>8} {'speedup':>8}")
        for sname, (N, K) in SHAPES.items():
            for M in (1, 8, 16, 32, 64, 128):
                a = torch.randint(-127, 128, (M, K), device=DEV, dtype=torch.int8)
                b = torch.randint(-127, 128, (K, N), device=DEV, dtype=torch.int8)
                int8_matmul(a, b)
                if M > 16:
                    fn_b = lambda: torch._int_mm(a, b); base = "_int_mm"
                else:
                    ah, bh = a.to(torch.float16), b.to(torch.float16)
                    fn_b = lambda: torch.matmul(ah, bh); base = "fp16-fallback"
                o, bb = _interleaved(lambda: int8_matmul(a, b), fn_b)
                print(f"  {sname:>14} {M:>4} {base:>14} {o*1e3:>8.1f} {bb*1e3:>8.1f} "
                      f"{bb/o:>7.2f}x")

        print("\n  (B) W8A16 weight-only int8 vs fp16 cuBLAS (no CUDA W8A16 kernel exists)")
        print(f"  {'shape':>14} {'M':>4} {'baseline':>14} {'ours_us':>8} {'base_us':>8} {'speedup':>8}")
        for sname, (N, K) in SHAPES.items():
            for M in (1, 8, 16, 32, 64):
                A = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
                q = torch.randint(-127, 128, (K, N), device=DEV, dtype=torch.int8)
                sc = torch.rand(N, device=DEV, dtype=torch.bfloat16) * 0.02 + 0.005
                Wh = torch.randn(N, K, device=DEV, dtype=torch.float16); Ah = A.to(torch.float16)
                w8a16_matmul(A, q, sc, N=N)
                o, bb = _interleaved(lambda: w8a16_matmul(A, q, sc, N=N),
                                     lambda: torch.nn.functional.linear(Ah, Wh))
                print(f"  {sname:>14} {M:>4} {'fp16-cuBLAS':>14} {o*1e3:>8.1f} {bb*1e3:>8.1f} "
                      f"{bb/o:>7.2f}x")
    finally:
        if lf is not None:
            fcntl.flock(lf, fcntl.LOCK_UN); lf.close()


if __name__ == "__main__":
    ok1 = bit_exact_int8()
    ok2 = acc_w8a16()
    speedup()
    print(f"\nVERIFY {'PASS' if (ok1 and ok2) else 'FAIL'} "
          f"(int8 bit-exact={ok1}, W8A16 accuracy={ok2})")
