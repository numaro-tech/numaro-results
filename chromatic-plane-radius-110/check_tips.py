"""Reproduce the one-conflict example using the exact verifier's four-color CNF."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def check(folder):
    cert = json.loads((folder / "certificate.json").read_text())
    for name in ("checked-sym.cnf", "five.txt"):
        if sha256((folder / name).read_bytes()).hexdigest() != cert["sha256"][name]:
            raise ValueError(f"{name} does not match the certificate")
    colors = list(map(int, (folder / "five.txt").read_text().split()))
    a, b = cert["bridge_zero_based"]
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
