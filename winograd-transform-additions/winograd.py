#!/usr/bin/env python3
"""Construct + verify 1D Winograd minimal-filtering algorithms F(m,r).

F(m,r) computes m outputs of an r-tap 1D convolution (correlation)
    y_i = sum_{j=0}^{r-1} g_j * d_{i+j},   i = 0..m-1
using n = m+r-1 multiplications, via three linear transforms:
    y = A^T @ ( (G @ g) (.) (B^T @ d) )          (.) = elementwise (Hadamard)
where  A^T is m x n  (output transform),
       G   is n x r  (filter transform),
       B^T is n x n  (input/data transform).

Construction (Toom-Cook / Vandermonde at n interpolation points, exact in sympy).
Derivation (verified algebraically, then checked symbolically + numerically):
  pick n points p_0..p_{n-1} (one may be the point at infinity).
  Generalized Vandermonde Phi:  finite row s = [p_s^0,...,p_s^{n-1}], inf row = e_{n-1}.
  Filter  G[s,j]  = p_s^j           (finite),     e_{r-1}  (inf)      -> n x r
  Output  A^T[i,s]= p_s^i           (finite),     e_{m-1}  (inf)      -> m x n
  Input   B^T     = (Phi^{-1})^T                                      -> n x n
  Key identity (proved):  A^T[i,s]*G[s,j] = Phi[s,i+j]  for all i,j (finite AND inf),
  hence  sum_s A^T[i,s] G[s,j] B^T[s,k] = (Phi^{-1} Phi)[k,i+j] = [k = i+j].   QED
"""
import sympy as sp
from sympy import Rational, Matrix, zeros, eye, oo, nsimplify

INF = oo  # use sympy.oo as the "point at infinity"


def build(m, r, points):
    """Return (AT, G, BT) as exact sympy Matrices for F(m,r) at the given n=m+r-1 points.
    `points` is a list of n distinct sympy numbers; at most one may be sympy.oo (infinity)."""
    n = m + r - 1
    points = [sp.oo if p is oo else sp.nsimplify(p) for p in points]
    assert len(points) == n, f"need n={n} points, got {len(points)}"
    fin = [p for p in points if p is not sp.oo]
    assert len(set(fin)) == len(fin), "finite points must be distinct"
    assert points.count(sp.oo) <= 1, "at most one point at infinity"

    Phi = zeros(n, n)
    G = zeros(n, r)
    AT = zeros(m, n)
    for s, p in enumerate(points):
        if p is sp.oo:
            for t in range(n):
                Phi[s, t] = 1 if t == n - 1 else 0
            for j in range(r):
                G[s, j] = 1 if j == r - 1 else 0
            for i in range(m):
                AT[i, s] = 1 if i == m - 1 else 0
        else:
            for t in range(n):
                Phi[s, t] = p ** t
            for j in range(r):
                G[s, j] = p ** j
            for i in range(m):
                AT[i, s] = p ** i
    BT = Phi.inv().T
    return AT, G, BT


def apply_algo(AT, G, BT, g, d):
    """Run the bilinear algorithm symbolically/numerically: y = AT @ ((G g) (.) (BT d))."""
    Gg = G * Matrix(g)
    Bd = BT * Matrix(d)
    had = Matrix([Gg[i] * Bd[i] for i in range(Gg.rows)])
    return AT * had


def direct_corr(m, r, g, d):
    """Reference: y_i = sum_j g_j d_{i+j}."""
    return [sum(g[j] * d[i + j] for j in range(r)) for i in range(m)]


def verify_symbolic(m, r, points):
    """Symbolic (exact, all-inputs) proof that the algorithm equals the correlation."""
    n = m + r - 1
    AT, G, BT = build(m, r, points)
    g = sp.symbols(f"g0:{r}")
    d = sp.symbols(f"d0:{n}")
    y = apply_algo(AT, G, BT, list(g), list(d))
    ref = direct_corr(m, r, list(g), list(d))
    ok = all(sp.expand(y[i] - ref[i]) == 0 for i in range(m))
    return ok, (AT, G, BT)


def verify_numeric(m, r, points, trials=200, lo=-9, hi=9, seed=0):
    """Independent numeric check on random integer filters/data (exact rational arithmetic)."""
    import random
    n = m + r - 1
    AT, G, BT = build(m, r, points)
    rng = random.Random(seed)
    for _ in range(trials):
        g = [sp.Integer(rng.randint(lo, hi)) for _ in range(r)]
        d = [sp.Integer(rng.randint(lo, hi)) for _ in range(n)]
        y = apply_algo(AT, G, BT, g, d)
        ref = direct_corr(m, r, g, d)
        if any(sp.simplify(y[i] - ref[i]) != 0 for i in range(m)):
            return False
    return True


# ----- standard point sets used in the literature (Lavin wincnn defaults) -----
STD_POINTS = {
    (2, 3): [0, 1, -1, INF],
    (4, 3): [0, 1, -1, 2, -2, INF],
    (6, 3): [0, 1, -1, 2, -2, Rational(1, 2), Rational(-1, 2), INF],
}


if __name__ == "__main__":
    for (m, r), pts in STD_POINTS.items():
        n = m + r - 1
        ok_s, (AT, G, BT) = verify_symbolic(m, r, pts)
        ok_n = verify_numeric(m, r, pts, trials=120)
        print(f"F({m},{r}) n={n} points={pts}")
        print(f"   symbolic_exact={ok_s}  numeric_random={ok_n}")
        if (m, r) == (2, 3):
            print("   A^T =", AT.tolist())
            print("   G   =", G.tolist())
            print("   B^T =", BT.tolist())
