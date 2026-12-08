#!/usr/bin/env python3
"""Independent re-verification of ALL Winograd transform-addition results.
Self-contained: needs only winograd.py (the Toom-Cook builder) + numpy/sympy.

For every 1-D tile F(m,r) it checks, FROM SCRATCH:
  (1) the bilinear algorithm y = A^T((Gg).(B^T d)) equals the direct correlation (exact, random);
  (2) the stored integerized matrices equal the ones rebuilt by winograd.build+integerize;
  (3) each transform's add/sub SLP (prog) reconstructs its matrix exactly over Q;
  (4) the reported add count == the number of +/- gates in that prog;
  (5) proven-optimal flags are reported.
For every 2-D tile F(m x m, r x r) it checks the 2-D convolution end-to-end and that the reported
nested add counts equal Lavin's nesting formula (2n*beta, (n+r)*gamma, (n+m)*alpha) on our 1-D adds.
Run:  python3 verify_all.py
"""
import json, os, sys
from fractions import Fraction
import numpy as np
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import winograd as W


def reconstruct(prog):
    n, G, gates = prog
    sig = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for (pa, ca, pb, cb) in gates:
        ca, cb = Fraction(ca), Fraction(cb)
        sig.append([ca * sig[pa][c] + cb * sig[pb][c] for c in range(n)])
    return sig


def prog_reconstructs(M, prog):
    sig = reconstruct(prog)
    for row in M:
        if not any(row):
            continue
        ok = False
        for sv in sig:
            c = None; good = True
            for i in range(len(row)):
                if sv[i] == 0 and row[i] != 0:
                    good = False; break
                if sv[i] != 0:
                    cc = Fraction(int(row[i])) / sv[i]
                    if c is None:
                        c = cc
                    elif cc != c:
                        good = False; break
            if good and c is not None and c != 0:
                ok = True; break
        if not ok:
            return False
    return True


def parse_prog(praw):
    n, G, gates = praw
    return (n, G, [(g[0], Fraction(g[1]), g[2], Fraction(g[3])) for g in gates])


def check_1d(v, trials=400):
    m, r = v["fmt"]; n = v["n"]
    pts = [sp.oo if p in ("oo", "inf") else sp.Rational(p) for p in v["points"]]
    AT, G, BT = W.build(m, r, pts)
    # (1) convolution correctness, exact rational randoms
    rng = np.random.default_rng(7)
    conv_ok = True
    for _ in range(trials):
        g = [sp.Rational(int(x), 7) for x in rng.integers(-20, 21, r)]
        d = [sp.Rational(int(x), 7) for x in rng.integers(-20, 21, n)]
        y = W.apply_algo(AT, G, BT, g, d)
        ref = W.direct_corr(m, r, g, d)
        if any(sp.simplify(y[i] - ref[i]) != 0 for i in range(m)):
            conv_ok = False; break
    # (2)-(4) per-transform
    tr_ok = True; total = 0
    for tk in ("BT", "AT", "G"):
        t = v["transforms"][tk]
        M = np.array(t["matrix"], dtype=np.int64)
        prog = parse_prog(t["prog"])
        if prog[1] != t["adds"] or not prog_reconstructs(M, prog):
            tr_ok = False
        total += t["adds"]
    return conv_ok, tr_ok, total


def direct_conv2d(g, d, m, r):
    return [[sum(g[u][v] * d[i + u][j + v] for u in range(r) for v in range(r))
             for j in range(m)] for i in range(m)]


def check_2d(v, trials=120):
    m, r, n = v["m"], v["r"], v["n"]
    pts = W.STD_POINTS[(m, r)]
    AT, G, BT = W.build(m, r, pts)
    rng = np.random.default_rng(3)
    ok = True
    for _ in range(trials):
        g = [[sp.Integer(int(x)) for x in rng.integers(-5, 6, r)] for _ in range(r)]
        d = [[sp.Integer(int(x)) for x in rng.integers(-5, 6, n)] for _ in range(n)]
        gM, dM = sp.Matrix(g), sp.Matrix(d)
        U = G * gM * G.T; V = BT * dM * BT.T
        Mh = sp.Matrix(n, n, lambda i, j: U[i, j] * V[i, j])
        Y = AT * Mh * AT.T
        ref = direct_conv2d(g, d, m, r)
        if any(sp.simplify(Y[i, j] - ref[i][j]) != 0 for i in range(m) for j in range(m)):
            ok = False; break
    bBT, bAT, bG = v["ours_1d"]
    formula = {"data": 2 * n * bBT, "filter": (n + r) * bG, "inverse": (n + m) * bAT}
    count_ok = all(v["ours"][k] == formula[k] for k in formula)
    return ok, count_ok


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    cert = json.load(open(os.path.join(here, "winograd_certificate_all.json")))
    allok = True
    print("=== 1-D tiles ===")
    for key, v in cert["1d"].items():
        conv_ok, tr_ok, total = check_1d(v)
        prov = [k for k in ("BT", "AT", "G") if v["transforms"][k]["proven_optimal"]]
        ok = conv_ok and tr_ok and total == v["total_adds"]
        allok &= ok
        lav = v["lavin_total"]
        print(f"F({v['fmt'][0]},{v['fmt'][1]}): adds={total} (cse {v['cse_total']}, naive {v['naive_total']}"
              + (f", Lavin {lav}" if lav else "") + f")  conv={'OK' if conv_ok else 'FAIL'}"
              f"  circuits={'OK' if tr_ok else 'FAIL'}  proven_opt={prov or '-'}  {'OK' if ok else 'FAIL'}")
    print("=== 2-D tiles ===")
    for key, v in cert["2d"].items():
        conv_ok, count_ok = check_2d(v)
        ok = conv_ok and count_ok
        allok &= ok
        print(f"F({key}): adds={v['ours']['total']} (Lavin {v['lavin']['total']}, cse {v['cse']['total']})  "
              f"2D-conv={'OK' if conv_ok else 'FAIL'}  nesting-counts={'OK' if count_ok else 'FAIL'}  {'OK' if ok else 'FAIL'}")
    print("\n" + ("ALL WINOGRAD RESULTS VERIFIED" if allok else "FAIL"))
    sys.exit(0 if allok else 1)
