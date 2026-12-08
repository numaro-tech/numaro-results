#!/usr/bin/env python3
"""
STANDALONE rigorous verifier for "packing 11 unit cubes into the smallest cube"
(AlphaEvolve Problem 6.35 / Friedman "cubes in cubes" n=11).

Given a configuration of 11 unit (side-1) cubes as centers + orientation quaternions,
this script certifies, by THREE independent methods:

  (1) INTERVAL SEPARATING-AXIS THEOREM (rigorous, mpmath interval arithmetic).
      For every pair of cubes it exhibits one of the 15 SAT axes on which the two
      projection intervals are provably disjoint. Separation of two convex cubes is
      scale-invariant in the axis, so axes need not be normalized. Rotations are built
      from the (exact float) quaternions with exact normalization inside interval
      arithmetic, so the verified objects are TRUE unit cubes. Also returns a rigorous
      UPPER BOUND on the side of the axis-aligned bounding cube (= the objective).

  (2) CONVEX QP MINIMUM DISTANCE (independent of SAT). For each pair it solves
      min ||p_A - p_B||^2, p_A in cube A, p_B in cube B (convex; L-BFGS-B). Positive
      minimum distance == non-overlap.

  (3) POINT-IN-CUBE SAMPLING (independent of both). A dense interior grid of each cube
      is mapped into every other cube's local frame; any strict inclusion == overlap.

A configuration BEATS a record value V iff (interval) all pairs are separated AND the
certified bounding-cube side is < V.

Record chain (all are the same dimensionless dilation factor = container_side/unit_side):
    Friedman 1998    : 2.912096
    AlphaEvolve 2025 : 2.894531        (arXiv:2511.02864, Problem 6.35)
    Berthold 2026    : 2.894446780592509  (arXiv:2605.04850; current published best)

Usage:  python3 verify.py solution.json
"""
import sys, json
import numpy as np

FRIEDMAN = 2.912096
ALPHAEVOLVE = 2.894531
BERTHOLD = 2.894446780592509
HALF = 0.5
VERTS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * HALF


# ----------------------------------------------------------------------------- #
# rotation from quaternion (float, for QP / sampling)                            #
# ----------------------------------------------------------------------------- #
def quat_to_R(q):
    q = np.asarray(q, float); q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# ----------------------------------------------------------------------------- #
# (1) rigorous interval SAT                                                      #
# ----------------------------------------------------------------------------- #
def interval_certify(centers, quats):
    import mpmath as mp
    from mpmath import iv
    iv.prec = 200
    LV = [(sx * mp.mpf('0.5'), sy * mp.mpf('0.5'), sz * mp.mpf('0.5'))
          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

    def ivq(v):
        return iv.mpf(repr(float(v)))

    def R_iv(q):
        w, x, y, z = (ivq(v) for v in q)
        n2 = w * w + x * x + y * y + z * z
        s = iv.mpf(2) / n2
        return [[1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
                [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
                [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)]]

    def verts_iv(c, R):
        cx, cy, cz = (ivq(t) for t in c)
        out = []
        for lx, ly, lz in LV:
            out.append((cx + R[0][0] * lx + R[0][1] * ly + R[0][2] * lz,
                        cy + R[1][0] * lx + R[1][1] * ly + R[1][2] * lz,
                        cz + R[2][0] * lx + R[2][1] * ly + R[2][2] * lz))
        return out

    def hi(p):
        return np.nextafter(float(p.b), np.inf)

    def lo(p):
        return np.nextafter(float(p.a), -np.inf)

    def col(R, k):
        return (R[0][k], R[1][k], R[2][k])

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def dot(v, u):
        return v[0] * u[0] + v[1] * u[1] + v[2] * u[2]

    def proj(vs, u):
        los = [lo(dot(v, u)) for v in vs]; his = [hi(dot(v, u)) for v in vs]
        return min(los), max(his)

    N = len(centers)
    Rs = [R_iv(q) for q in quats]
    Vs = [verts_iv(centers[i], Rs[i]) for i in range(N)]
    ax_hi = [None] * 3; ax_lo = [None] * 3
    for i in range(N):
        for v in Vs[i]:
            for d in range(3):
                h, l = hi(v[d]), lo(v[d])
                ax_hi[d] = h if ax_hi[d] is None else max(ax_hi[d], h)
                ax_lo[d] = l if ax_lo[d] is None else min(ax_lo[d], l)
    side_ub = max(ax_hi[d] - ax_lo[d] for d in range(3))
    all_sep = True; min_gap = float('inf'); worst = None
    for i in range(N):
        for j in range(i + 1, N):
            axes = [col(Rs[i], 0), col(Rs[i], 1), col(Rs[i], 2),
                    col(Rs[j], 0), col(Rs[j], 1), col(Rs[j], 2)]
            for a in range(3):
                for b in range(3):
                    axes.append(cross(col(Rs[i], a), col(Rs[j], b)))
            sep = False; gap = 0.0
            for u in axes:
                nn = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
                nlo = lo(nn)
                if nlo <= 0:
                    continue
                nrm = float(mp.sqrt(nlo))
                aMin, aMax = proj(Vs[i], u); bMin, bMax = proj(Vs[j], u)
                if aMax < bMin:
                    sep, gap = True, (bMin - aMax) / nrm; break
                if bMax < aMin:
                    sep, gap = True, (aMin - bMax) / nrm; break
            if not sep:
                all_sep = False; worst = (i, j); min_gap = 0.0
            else:
                min_gap = min(min_gap, gap)
    return side_ub, all_sep, min_gap, worst


# ----------------------------------------------------------------------------- #
# (2) independent convex-QP minimum distance                                     #
# ----------------------------------------------------------------------------- #
def qp_min_distance(centers, Rs):
    from scipy.optimize import minimize
    def pair(cA, RA, cB, RB):
        def f(xx):
            a, b = xx[:3], xx[3:]
            d = (cA + RA @ a) - (cB + RB @ b)
            return d @ d, np.concatenate([2 * RA.T @ d, -2 * RB.T @ d])
        best = np.inf
        for _ in range(4):
            r = minimize(f, np.random.uniform(-HALF, HALF, 6), jac=True, method='L-BFGS-B',
                         bounds=[(-HALF, HALF)] * 6, options={'ftol': 1e-18, 'gtol': 1e-14})
            best = min(best, r.fun)
        return np.sqrt(max(best, 0.0))
    N = len(centers); m = np.inf
    for i in range(N):
        for j in range(i + 1, N):
            m = min(m, pair(centers[i], Rs[i], centers[j], Rs[j]))
    return m


# ----------------------------------------------------------------------------- #
# (3) independent point-in-cube sampling                                         #
# ----------------------------------------------------------------------------- #
def sampling_overlap(centers, Rs, ngrid=30):
    t = np.linspace(-HALF, HALF, ngrid)
    X, Y, Z = np.meshgrid(t, t, t)
    vol = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    N = len(centers); world = [vol @ Rs[i].T + centers[i] for i in range(N)]
    overl = 0
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            loc = (world[i] - centers[j]) @ Rs[j]
            overl += int(np.all(np.abs(loc) < HALF, axis=1).sum())
    return overl


def bounding_side_float(centers, Rs):
    allv = np.concatenate([VERTS @ Rs[i].T + centers[i] for i in range(len(centers))], 0)
    return float((allv.max(0) - allv.min(0)).max())


# ----------------------------------------------------------------------------- #
def main(path):
    data = json.load(open(path))
    centers = np.array(data['centers'], float)
    quats = np.array(data['quaternions'], float)
    assert centers.shape == (11, 3) and quats.shape == (11, 4), "expect 11 cubes"
    Rs = [quat_to_R(q) for q in quats]

    print(f"Loaded {len(centers)} unit cubes from {path}\n")
    print("(1) RIGOROUS interval separating-axis certification (mpmath, prec 200)...")
    side_ub, all_sep, min_gap, worst = interval_certify(centers, quats)
    print(f"    certified bounding-cube side (upper bound) = {side_ub:.15f}")
    print(f"    all 55 pairs provably separated            = {all_sep}"
          + ("" if all_sep else f"  (FAILED pair {worst})"))
    print(f"    smallest certified separating gap          = {min_gap:.3e}\n")

    print("(2) INDEPENDENT convex-QP minimum pairwise distance...")
    md = qp_min_distance(centers, Rs)
    print(f"    min distance between any two cubes         = {md:.3e}  ({'separated' if md>1e-11 else 'TOUCHING/OVERLAP'})\n")

    print("(3) INDEPENDENT point-in-cube sampling (30^3 interior pts/cube)...")
    ov = sampling_overlap(centers, Rs)
    print(f"    interior samples of one cube inside another= {ov}  ({'no overlap' if ov==0 else 'OVERLAP'})\n")

    sf = bounding_side_float(centers, Rs)
    print(f"    float bounding-cube side                   = {sf:.12f}\n")

    print("=" * 64)
    valid = all_sep and md > 1e-11 and ov == 0
    print(f"VALID PACKING (all 3 methods agree non-overlapping): {valid}")
    print(f"Certified side s <= {side_ub:.12f}")
    for name, v in [("Friedman 1998", FRIEDMAN), ("AlphaEvolve 2025", ALPHAEVOLVE),
                    ("Berthold 2026 ", BERTHOLD)]:
        beat = valid and side_ub < v
        print(f"  vs {name} = {v:.12f} : margin {v - side_ub:+.3e}  "
              f"=> {'BEATS (certified)' if beat else 'no'}")
    print("=" * 64)
    return valid and side_ub < BERTHOLD


if __name__ == "__main__":
    ok = main(sys.argv[1] if len(sys.argv) > 1 else "solution_11cubes.json")
    sys.exit(0 if ok else 1)
