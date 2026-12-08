"""Shared EXACT win-gates for the AlphaEvolve-paper targets (arXiv:2511.02864, Tao et al.).
All agents MUST verify candidate records through these — a record only counts if it passes here.
Only solution.py-style search is yours; do NOT weaken these checks.

RECORDS TO BEAT (current AlphaEvolve values):
  6.59 no-isosceles grid:  64x64 -> 112 ;  100x100 -> 164  (paper flags 164 "still not optimal")
  6.60 no-5-on-sphere [n]^3:  C(7)=21 C(8)=23 C(9)=26 C(10)=28  C(11)>=31  C(12)>=33 ; large n open
"""
import itertools


def no_isosceles_ok(pts):
    """6.59: True iff NO 3 points form an isosceles triangle (incl. degenerate 3-collinear-equally-spaced).
    Exact equivalent: for every point P, all squared distances P->others are DISTINCT."""
    pts = [tuple(int(c) for c in p) for p in pts]
    if len(set(pts)) != len(pts):
        return False
    for i, P in enumerate(pts):
        seen = set()
        for j, Q in enumerate(pts):
            if i == j:
                continue
            d = (P[0] - Q[0]) ** 2 + (P[1] - Q[1]) ** 2
            if d in seen:
                return False
            seen.add(d)
    return True


def _idet(M):
    """Exact integer determinant (fraction-free Bareiss, pure python int -> no overflow, exact)."""
    n = len(M)
    A = [row[:] for row in M]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if A[i][k] != 0), None)
            if sw is None:
                return 0
            A[k], A[sw] = A[sw], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    return sign * A[n - 1][n - 1]


def no5_on_sphere_ok(pts):
    """6.60: True iff NO 5 of the points lie on a common sphere OR plane in R^3.
    5 pts cospherical/coplanar <=> 5x5 lifted determinant [x^2+y^2+z^2, x, y, z, 1] == 0 (exact int)."""
    pts = [tuple(int(c) for c in p) for p in pts]
    if len(set(pts)) != len(pts):
        return False
    rows = [[p[0] ** 2 + p[1] ** 2 + p[2] ** 2, p[0], p[1], p[2], 1] for p in pts]
    for c in itertools.combinations(range(len(pts)), 5):
        if _idet([rows[i] for i in c]) == 0:
            return False
    return True


if __name__ == "__main__":
    # self-test: verifiers must catch the canonical violations
    assert not no_isosceles_ok([(0, 0), (1, 0), (2, 0)]), "must catch collinear-equally-spaced"
    assert no_isosceles_ok([(0, 0), (1, 0), (0, 2)]), "right-ish scalene ok"
    # 5 coplanar points (z=0) must be rejected; a generic 4-point set is fine (only 5-subsets checked)
    assert not no5_on_sphere_ok([(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 3, 0), (1, 4, 0)]), "must catch 5 coplanar"
    assert no5_on_sphere_ok([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]), "4 pts always ok"
    print("ae_verify self-test PASS (both win-gates catch canonical violations, exact integer)")
