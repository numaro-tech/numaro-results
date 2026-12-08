#!/usr/bin/env python3
"""
verify.py -- STANDALONE exhaustive verifier for the covering-array beats in this directory.

For each beat in beats.json it reads the explicit array (arrays/<name>.txt) and checks
EXHAUSTIVELY that it is a valid covering array CA(N; t, k, v): for EVERY one of the C(k,t)
column-subsets, all v^t symbol-tuples occur in some row.  It then confirms N is strictly below
Colbourn's listed best-known CAN(t,k,v) (recorded per beat; Colbourn tables Nov-2024 snapshot,
mirrored at data2intelligence.de == the colbournBigFrame object of the CAs R package).

Deps: numpy required; numba used if present (much faster for large C(k,t), e.g. C(72,6)=1.6e9),
else a pure-numpy fallback (correct but slow on the largest instances).
A beat is CONFIRMED iff valid AND N < listed.

Usage: python verify.py [NAME ...]
"""
import json, math, os, sys, time, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False


if HAVE_NUMBA:
    @njit(cache=True)
    def _unrank(idx, k, t, out):
        x = idx; c = k; r = t; pos = 0
        for _ in range(t):
            c2 = c - 1
            while c2 >= r:
                num = 1.0
                for j in range(r):
                    num *= (c2 - j)
                den = 1.0
                for j in range(1, r + 1):
                    den *= j
                if num / den <= x:
                    break
                c2 -= 1
            num = 1
            for j in range(r):
                num *= (c2 - j)
            den = 1
            for j in range(1, r + 1):
                den *= j
            x -= num // den
            out[pos] = c2; pos += 1; c = c2; r -= 1
        for i in range(t):
            out[i] = k - 1 - out[i]

    @njit(parallel=True, cache=True)
    def _verify_numba(A, t, v, total, pw):
        N, k = A.shape
        vt = 1
        for _ in range(t):
            vt *= v
        full = np.uint64(0xFFFFFFFFFFFFFFFF) if vt >= 64 else np.uint64((np.uint64(1) << np.uint64(vt)) - np.uint64(1))
        bad = 0
        for idx in prange(total):
            cols = np.empty(t, dtype=np.int64)
            _unrank(idx, k, t, cols)
            mask = np.uint64(0); one = np.uint64(1)
            for r in range(N):
                code = np.int64(0)
                for j in range(t):
                    code += A[r, cols[j]] * pw[j]
                mask |= (one << np.uint64(code))
                if mask == full:
                    break
            if mask != full:
                bad += 1
        return bad


def verify_ca_exhaustive(A, t, v):
    A = np.ascontiguousarray(np.asarray(A, dtype=np.int64))
    N, k = A.shape
    assert A.min() >= 0 and A.max() <= v - 1, "symbols out of range"
    vt = v ** t
    pw = (v ** np.arange(t)).astype(np.int64)
    total = math.comb(k, t)
    if HAVE_NUMBA and vt <= 64:
        bad = int(_verify_numba(A, t, v, total, pw))
        return (bad == 0, bad, total)
    # pure-numpy fallback
    bad = 0
    if vt <= 64:
        full = np.uint64((1 << vt) - 1); one = np.uint64(1); BATCH = 300_000; buf = []
        def flush():
            nonlocal bad, buf
            if not buf:
                return
            sb = np.array(buf, dtype=np.int64)
            codes = (A[:, sb] @ pw).astype(np.uint64)
            masks = np.bitwise_or.reduce(one << codes, axis=0)
            bad += int(np.count_nonzero(masks != full)); buf = []
        for cols in itertools.combinations(range(k), t):
            buf.append(cols)
            if len(buf) >= BATCH:
                flush()
        flush()
    else:
        for cols in itertools.combinations(range(k), t):
            if np.unique(A[:, list(cols)] @ pw).size != vt:
                bad += 1
    return (bad == 0, bad, total)


def main():
    beats = json.load(open(os.path.join(HERE, "beats.json")))
    want = set(sys.argv[1:])
    rows, all_ok = [], True
    for b in beats:
        if want and b["name"] not in want:
            continue
        name, t, k, v, N, listed = b["name"], b["t"], b["k"], b["v"], b["N"], b["listed_CAN"]
        A = np.loadtxt(os.path.join(HERE, "arrays", name + ".txt"), dtype=np.int64)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        assert A.shape == (N, k), f"{name}: shape {A.shape} != ({N},{k})"
        t0 = time.time()
        ok, bad, total = verify_ca_exhaustive(A, t, v)
        beat = ok and N < listed
        all_ok &= beat
        rows.append((name, beat, listed - N))
        print(f"{'OK ' if beat else 'XX '} {name:14} CA({N};{t},{k},{v}) valid={ok} "
              f"colsets={total:,} uncovered={bad} listed={listed} gain={listed-N:+d} ({time.time()-t0:.1f}s)")
    saved = sum(r[2] for r in rows if r[1])
    print("\n" + ("ALL BEATS CONFIRMED" if all_ok and rows else "SOME FAILED"))
    print(f"confirmed: {sum(1 for r in rows if r[1])}/{len(rows)}; total rows saved vs Colbourn: {saved}")
    return 0 if (all_ok and rows) else 1


if __name__ == "__main__":
    sys.exit(main())
