"""Reproduce the one-conflict example using the exact verifier's four-color CNF."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def check_rotation(rows, b):
    """Compare corresponding coordinates coefficient by coefficient over Q(√3,√7,√11)."""
    if rows[0] != [0]*16 or rows[1] != [4096] + [0]*15:
        raise ValueError("the hinge or the 8/9 tip does not match the construction")
    # Multiplication by √7 toggles bit 1 in the basis mask. A second √7 contributes 7.
    for original, rotated in zip(rows[1:b], rows[b:], strict=True):
        x, y = original[:8], original[8:]
        for k in range(8):
            factor = 45 if k & 2 else 45*7
            if (128*rotated[k] != 47*x[k] - factor*y[k ^ 2] or
                    128*rotated[k+8] != 47*y[k] + factor*x[k ^ 2]):
                raise ValueError("the second copy differs from the exact rotation")
    print(f"Two copies of {b} points share the origin. Exact rotation verified.")


def check(folder):
    cert = json.loads((folder / "certificate.json").read_text())
    for name in ("checked-sym.cnf", "five.txt", "graph.txt"):
        if sha256((folder / name).read_bytes()).hexdigest() != cert["sha256"][name]:
            raise ValueError(f"{name} does not match the certificate")
    colors = list(map(int, (folder / "five.txt").read_text().split()))
    a, b = cert["bridge_zero_based"]
    rows = [list(map(int, row.split())) for row in (folder / "graph.txt").read_text().splitlines()]
    check_rotation(rows, b)
    if colors.count(4) != 1 or colors[b] != 4 or colors[a] != colors[0]:
        raise ValueError("unexpected tip colors")
    colors[b] = colors[a]
    if colors[1:b] != colors[b:]:
        raise ValueError("four-color assignments differ between halves")
    cross, conflicts = [], []
    with (folder / "checked-sym.cnf").open() as cnf:
        next(cnf)  # DIMACS header
        for _ in colors:
            next(cnf)  # one positive clause per vertex
        for _ in range(cert["edges"]):
            # Each edge contributes four binary clauses, in color order.
            x, y, _ = map(int, next(cnf).split())
            i, j = (-x - 1) // 4, (-y - 1) // 4
            for _ in range(3):
                next(cnf)
            if 0 < i < b <= j:
                cross.append((i, j))
            if colors[i] == colors[j]:
                conflicts.append((i, j))
    if cross != [(a, b)] or conflicts != cross:
        raise ValueError("unexpected cross edges or color conflicts")
    print(f"Only cross edge and only four-color conflict in this assignment: {a} -- {b}")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("g14463"))
