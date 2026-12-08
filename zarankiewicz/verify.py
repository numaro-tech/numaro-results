"""Verify every saved K3,3-free incidence matrix and report its lower bound."""
from itertools import combinations
from pathlib import Path
import json

paths = sorted(Path(__file__).parent.glob("best_*.json"))
assert paths
for path in paths:
    _, m, n = path.stem.split("_")
    matrix = json.loads(path.read_text())
    assert len(matrix) == int(m)
    assert all(len(row) == int(n) and all(v in (0, 1) for v in row) for row in matrix)
    rows = [{i for i, v in enumerate(row) if v} for row in matrix]
    assert all(len(a & b & c) < 3 for a, b, c in combinations(rows, 3)), path
    print(f"z({m},{n};3,3) >= {sum(map(len, rows))}")
