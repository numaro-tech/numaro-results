#!/usr/bin/env python3
"""Check the supplied graph from its coordinates. No search code required."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def audit_spindle(rows, colours, ref):
    """Reconstruct from scratch using the original Shukla subfield routines."""
    from fractions import Fraction
    import numpy as np

    def split(vec):
        return (
            [x if i & 2 == 0 else 0 for i, x in enumerate(vec)],
            [vec[i + 2] if i & 2 == 0 else 0 for i in range(len(vec))],
        )

    precision = 10**30
    lo, hi = ref.sqrt_bounds(7, precision)
    step = 10**8

    def coordinate(vec):
        u, v = split(vec)
        a, b = ref.field_bounds(u, precision)
        products = [t * z / precision for t in ref.field_bounds(v, precision) for z in (lo, hi)]
        # Convert the reference routine's denominator to this witness's.
        lower = (a + min(products)) * Fraction(ref.DEN, 4608)
        upper = (b + max(products)) * Fraction(ref.DEN, 4608)
        x = (lower * step) // 1
        if not (x <= step * lower <= step * upper < x + 2):
            raise ValueError("unresolved coordinate rounding")
        return x, max(abs(lower), abs(upper))

    xy = []
    for row in rows:
        x, a = coordinate(row[:8])
        y, b = coordinate(row[8:])
        if a * a + b * b >= Fraction(121, 100):
            raise ValueError("reference containment failed")
        xy.append((x, y))
    if len(set(map(tuple, rows))) != len(rows):
        raise ValueError("duplicate vertex in audit")
    # Each coordinate error lies in [0,2). The error in a distance
    # measured in grid steps is below sqrt(2)*2 < 3. No floats.
    x, y = np.array(xy, dtype=np.int64).T
    found = []
    for start in range(0, len(rows), 128):
        q = (x[start : start + 128, None] - x) ** 2 + (y[start : start + 128, None] - y) ** 2
        ii, jj = np.where(((step - 3) ** 2 <= q) & (q <= (step + 3) ** 2))
        for i, j in zip((ii + start).tolist(), jj.tolist()):
            if j <= i:
                continue
            u, v = split([a - b for a, b in zip(rows[i], rows[j])])
            a, b = ref.sq_norm(u), ref.sq_norm(v)
            if [s + 7 * t for s, t in zip(a, b)] != [4608**2] + [0] * 7:
                continue
            c = ref.sq_norm([s + t for s, t in zip(u, v)])
            if c == [s + t for s, t in zip(a, b)]:
                if colours[i] == colours[j]:
                    raise ValueError("reference colouring failed")
                found.append((i, j))
    return found


def verify_spindle(folder, shukla=None, symmetry=False):
    """Standalone check of an ordinary unit-distance graph in Q(sqrt3,sqrt7,sqrt11).

    Inputs graph.txt (sixteen signed integers per point in basis-mask order,
    denominator 4608), five.txt (one colour in 0..4 per line). Only graph.txt
    determines the clauses. No lattice, wheel, edge list or solver is trusted.
    """
    from pathlib import Path
    from math import isqrt
    import importlib.util
    import numpy as np

    root = Path(folder)
    rows = [list(map(int, row.split())) for row in (root / "graph.txt").read_text().splitlines()]
    n = len(rows)

    def require(test, error):
        if not test:
            raise ValueError(error)

    require(n > 0 and all(len(r) == 16 for r in rows), "bad graph")
    require(len(set(map(tuple, rows))) == n, "duplicate point")
    require(max(abs(x) for row in rows for x in row) < 1000000, "64-bit bound")
    den = 4608
    rad = [1, 3, 7, 21, 11, 33, 77, 231]
    vals = np.array(rows, dtype=np.int64)
    # Rational interval enclosures of the actual coordinates. No floats.
    scale = 10**30
    lo = [isqrt(x * scale * scale) for x in rad]

    def upper(vec):
        v = sum(x * s for x, s in zip(vec, lo))
        return max(abs(v + sum(min(t, 0) for t in vec)), abs(v + sum(max(t, 0) for t in vec)))

    worst = max(upper(row[:8]) ** 2 + upper(row[8:]) ** 2 for row in rows)
    require(100 * worst < (11 * den * scale) ** 2, "not strictly inside radius 11/10")
    print(
        "strict radius 11/10 verified, upper radius in billionths",
        isqrt(worst * 10**18) // (scale * den) + 1,
        flush=True,
    )
    ref = None
    if shukla:
        spec = importlib.util.spec_from_file_location("reference", shukla)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)

    # Rational coefficient of squared distance. With inputs <10^6 all
    # intermediates, including the radical tests, are below 2^63.
    weights = np.array(rad * 2, dtype=np.int64)
    w = vals * weights
    norms = (vals * w).sum(axis=1)
    edges = []
    for start in range(0, n, 128):
        chunk = w[start : start + 128]
        ii, jj = np.where(
            norms[start : start + 128, None] + norms[None, :] - 2 * (chunk @ vals.T) == den**2
        )
        ii += start
        select = ii < jj
        ii, jj = ii[select], jj[select]
        delta = (vals[ii] - vals[jj]).reshape(-1, 2, 8)
        keep = np.ones(len(ii), dtype=bool)
        for mask in range(1, 8):
            coeff = sum(
                rad[t & (t ^ mask)] * (delta[:, :, t] * delta[:, :, t ^ mask]).sum(1)
                for t in range(8)
            )
            keep &= coeff == 0
        edges.extend(zip(ii[keep].tolist(), jj[keep].tolist()))
    cols = list(map(int, (root / "five.txt").read_text().split()))
    require(len(cols) == n and all(0 <= c < 5 for c in cols), "bad colour")
    require(all(cols[i] != cols[j] for i, j in edges), "monochromatic edge")
    if ref is not None:
        require(audit_spindle(rows, cols, ref) == edges, "independent edge sets differ")
        print("Independent interval projection and reference norm audit passed", flush=True)
    adj = [set() for _ in rows]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    tri = next(
        (i, j, min(common)) for i, j in edges if (common := {k for k in adj[i] & adj[j] if k > j})
    )
    units = [4 * v + c + 1 for c, v in enumerate(tri)]
    if symmetry:
        # In a hypothetical colouring one end of the bridge differs from
        # vertex zero. A verified automorphism can place that end first.
        h = (n - 1) // 2
        swap = [0] + list(range(1 + h, n)) + list(range(1, 1 + h))
        require(n % 2 == 1 and tri[0] == 0 and h + 1 in adj[1], "bridge or pin absent")
        require(all(swap[i] in adj[swap[j]] for i, j in edges), "invalid automorphism")
    target = root / ("checked-sym.cnf" if symmetry else "checked.cnf")
    with target.open("w") as f:
        print("p cnf", n * 4, n + len(edges) * 4 + 3 + int(symmetry), file=f)
        for i in range(n):
            print(4 * i + 1, 4 * i + 2, 4 * i + 3, 4 * i + 4, 0, file=f)
        for i, j in edges:
            for c in range(1, 5):
                print(-4 * i - c, -4 * j - c, 0, file=f)
        for x in units:
            print(x, 0, file=f)
        if symmetry:
            print(-1, -5, 0, file=f)
    print(
        "vertices",
        n,
        "edges",
        len(edges),
        "pairs",
        n * (n - 1) // 2,
        "triangle",
        tri,
        "proper five-colouring, optional reference check",
        bool(ref),
        flush=True,
    )
    return n, len(edges), isqrt(worst * 10**18) // (scale * den) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shukla", type=Path, help="Optional original arXiv ancillary verify.py")
    parser.add_argument("--plain", action="store_true", help="Also supported for geometry only")
    parser.add_argument("--drat-trim", help="Path to drat-trim, to verify the binary proof")
    parser.add_argument("--proof", type=Path, help="Optional path to an external proof")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    swap = not args.plain
    claim = json.loads((root / "certificate.json").read_text())

    def check_file(filename, path=None):
        h = hashlib.sha256()
        with (path or root / filename).open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        if h.hexdigest() != claim["sha256"][filename]:
            raise ValueError(f"{filename} digest differs from certificate")

    check_file("graph.txt")
    check_file("five.txt")
    n, m, radius = verify_spindle(root, args.shukla, swap)
    if not (
        n == claim["vertices"] < claim["comparison_vertices"] == 31171
        and m == claim["edges"]
        and claim["open_radius"] == "11/10"
        and radius == claim["upper_radius_billionths"] < 1100000000
        and claim["chromatic_number"] == 5
    ):
        raise ValueError("claim mismatch")
    cnf = "checked-sym.cnf" if swap else "checked.cnf"
    check_file(cnf)
    if not args.drat_trim:
        print("Geometry and colouring passed. A lower bound requires the proof check.")
        return
    if args.plain:
        raise ValueError("the supplied proof uses the checked swap, omit --plain")
    filename = "sym.drat"
    proof = args.proof or root / filename
    check_file(filename, proof)
    res = subprocess.run(
        [args.drat_trim, str(root / cnf), str(proof)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(res.stdout)
    if res.returncode or "s VERIFIED" not in res.stdout.splitlines():
        raise ValueError("failed proof validation")
    print("Verified chromatic number 5 in the open disk of radius 11/10.")


if __name__ == "__main__":
    main()
