#!/usr/bin/env python3
"""STANDALONE verifier for the additive-complexity matrix-multiplication records.

No external dependencies beyond numpy. For each record it performs THREE independent checks:

  (1) BRENT validity   : einsum('sa,sb,sc->abc', U, V, W) == T_{n1,n2,n3} exactly over Z
                         (the scheme really multiplies an n1xn2 by an n2xn3 matrix at the stated rank).
  (2) MONTE-CARLO      : evaluate the scheme on random integer A,B and compare to A@B (catches any
                         index/convention bug independent of the Brent tensor).
  (3) SLP RECOUNT      : for each side (U, V, and W^T = the output-combination map) load the supplied
                         add/sub straight-line program, REBUILD the coefficient matrix over Z from the
                         program, assert it equals the side's matrix, and recount the gates. The sum of
                         the three gate counts must equal the claimed 'new_additions'.

A record PASSES only if all three checks pass AND new_additions < old_additions (the prior best-known,
which is the STRONGER of the FMM-project reduced count and the DPS 'plinopt' reducer; see README).

Counting convention: each add/sub gate (x +- y) costs 1; scalar sign-flips, copies and fan-out are free.
This is exactly the convention of the FMM project's 'reduced' counts and of plinopt's <adds,muls> (muls=0
for ternary schemes). Additive complexity of the scheme = F(U) + F(V) + F(W^T).

Usage: python3 verify.py [records.json]   (default: records.json next to this file)
"""
import sys, os, json
import numpy as np


def mm_tensor(n1, n2, n3):
    """Matrix-multiplication tensor for (n1 x n2)*(n2 x n3): A[r,k]->a=r*n2+k, B[k,c]->b=k*n3+c,
    C[r,c]->index c*n1+r (the corpus W column convention)."""
    T = np.zeros((n1 * n2, n2 * n3, n3 * n1), dtype=np.int64)
    for r in range(n1):
        for k in range(n2):
            for c in range(n3):
                T[r * n2 + k, k * n3 + c, c * n1 + r] = 1
    return T


def brent_ok(U, V, W, n1, n2, n3):
    U = np.asarray(U, np.int64); V = np.asarray(V, np.int64); W = np.asarray(W, np.int64)
    if U.shape[1] != n1 * n2 or V.shape[1] != n2 * n3 or W.shape[1] != n3 * n1:
        return False, "shape mismatch"
    That = np.einsum('sa,sb,sc->abc', U, V, W)
    return np.array_equal(That, mm_tensor(n1, n2, n3)), "tensor identity"


def montecarlo_ok(U, V, W, n1, n2, n3, trials=1000, seed=12345):
    rng = np.random.default_rng(seed)
    U = np.asarray(U, np.int64); V = np.asarray(V, np.int64); W = np.asarray(W, np.int64)
    for _ in range(trials):
        A = rng.integers(-6, 7, size=(n1, n2)); B = rng.integers(-6, 7, size=(n2, n3))
        prod = (U @ A.reshape(-1)) * (V @ B.reshape(-1))
        C = np.zeros((n1, n3), dtype=np.int64)
        for r in range(n1):
            for c in range(n3):
                C[r, c] = int(W[:, c * n1 + r] @ prod)
        if not np.array_equal(C, A @ B):
            return False
    return True


def slp_rebuild(prog, n_inputs):
    """Rebuild every target row (as a length-n_inputs integer vector) from the add/sub SLP.
    prog = {n, gates:[[pa,pb,sb]], tgts:[[q,st]]}. Returns the matrix (len(tgts) x n_inputs)."""
    n = prog["n"]
    assert n == n_inputs, f"SLP input count {n} != matrix cols {n_inputs}"
    sig = [np.eye(n, dtype=np.int64)[i] for i in range(n)]
    for (pa, pb, sb) in prog["gates"]:
        assert sb in (1, -1), "gate sign must be +-1"
        assert 0 <= pa < len(sig) and 0 <= pb < len(sig), "gate references a future/invalid signal"
        sig.append(sig[pa] + sb * sig[pb])
    rows = []
    for (q, st) in prog["tgts"]:
        assert st in (1, -1), "target sign must be +-1"
        assert 0 <= q < len(sig), "target references invalid signal"
        rows.append(st * sig[q])
    return np.array(rows, dtype=np.int64)


def verify_record(rec):
    n1, n2, n3 = rec["dims"]
    U = np.array(rec["U"], np.int64); V = np.array(rec["V"], np.int64); W = np.array(rec["W"], np.int64)
    msgs = []
    ok = True

    bok, _ = brent_ok(U, V, W, n1, n2, n3)
    msgs.append(f"Brent={'OK' if bok else 'FAIL'}")
    ok &= bok

    mok = montecarlo_ok(U, V, W, n1, n2, n3)
    msgs.append(f"MonteCarlo={'OK' if mok else 'FAIL'}")
    ok &= mok

    Wt = W.T
    sidemats = {"U": U, "V": V, "Wt": Wt}
    total = 0
    for nm in ("U", "V", "Wt"):
        M = sidemats[nm]
        prog = rec["slp"][nm]
        recon = slp_rebuild(prog, M.shape[1])
        good = recon.shape == M.shape and np.array_equal(recon, M)
        g = len(prog["gates"])
        claimed = rec["parts"][nm]
        side_ok = good and (g == claimed)
        msgs.append(f"{nm}: SLP_rebuild={'OK' if good else 'FAIL'} gates={g}(claim {claimed})")
        ok &= side_ok
        total += g

    recount_ok = (total == rec["new_additions"])
    msgs.append(f"recount {total} == new_additions {rec['new_additions']}: {'OK' if recount_ok else 'FAIL'}")
    ok &= recount_ok

    improved = rec["new_additions"] < rec["old_additions"]
    msgs.append(f"new {rec['new_additions']} < old(best-known) {rec['old_additions']}: {'OK' if improved else 'FAIL'}")
    ok &= improved

    return ok, msgs


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.json")
    data = json.load(open(path))
    records = data["records"] if isinstance(data, dict) else data
    allok = True
    print(f"Verifying {len(records)} record(s) from {path}\n")
    for rec in records:
        ok, msgs = verify_record(rec)
        allok &= ok
        head = f"[{'PASS' if ok else 'FAIL'}] {rec['format']} rank {rec['rank']}: " \
               f"{rec['old_additions']} -> {rec['new_additions']} additions (margin {rec['old_additions']-rec['new_additions']})"
        print(head)
        for m in msgs:
            print(f"        - {m}")
        print()
    print("=" * 60)
    print("ALL RECORDS VERIFIED" if allok else "SOME RECORDS FAILED")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
