"""Check the five explicit independent sets in C7 × C9 × Cn (strong product)."""
from itertools import combinations
from pathlib import Path
import json

for n in (9, 11, 13, 15, 17):
    bound = 13 * n // 2
    path = Path(__file__).with_name(f"witness_C7C9C{n}_{bound}.json")
    witness = json.loads(path.read_text())
    sizes = [7, 9, n]
    points = witness.get("S", witness.get("set"))
    assert witness.get("ns", witness.get("dims")) == sizes
    assert len(points) == witness.get("alpha", witness.get("size")) == bound
    for point in points:
        assert len(point) == 3 and all(isinstance(x, int) and 0 <= x < m for x, m in zip(point, sizes))
    for a, b in combinations(points, 2):
        distances = [min(abs(x-y), m-abs(x-y)) for x, y, m in zip(a, b, sizes)]
        assert max(distances) > 1, (a, b)
    print(f"C7 × C9 × C{n}: {bound} independent vertices")
