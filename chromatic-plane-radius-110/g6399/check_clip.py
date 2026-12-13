"""Count what a concentric crop of the 1.12 example to radius 1.10 would remove."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

from verify import DEN, ksq, load_graph, sign_of


def inside(row, cx, cy):
    x, y = row[:8], row[8:]
    x[0] -= DEN * cx
    y[0] -= DEN * cy
    squared = [a + b for a, b in zip(ksq(x), ksq(y))]
    squared[0] -= (DEN * Fraction(11, 10))**2
    return sign_of(squared) < 0


def main(formula):
    root = Path(__file__).parent
    graph = root / "g6399_r112.txt"
    cert = json.loads((root / "g6399_r112_certificate.json").read_text())
    for name, path in [(graph.name, graph), ("certified.cnf", formula)]:
        if sha256(path.read_bytes()).hexdigest() != cert["sha256"][name]:
            raise ValueError(f"{name} digest differs from certificate")
    center = tuple(map(Fraction, cert["center"]))
    keep = [inside(row, *center) for row in load_graph(graph)]
    count = 0
    with formula.open() as cnf:
        next(cnf)  # DIMACS header
        for _ in keep:
            next(cnf)  # one positive clause per vertex
        for _ in range(cert["edges"]):
            # One clause per color for each edge, as written by verify.py.
            x, y, _ = map(int, next(cnf).split())
            count += keep[(-x-1)//4] and keep[(-y-1)//4]
            for _ in range(3):
                next(cnf)
    print(f"Vertices kept: {sum(keep)}, removed: {len(keep) - sum(keep)}")
    print(f"Edges kept: {count}, removed: {cert['edges'] - count}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
