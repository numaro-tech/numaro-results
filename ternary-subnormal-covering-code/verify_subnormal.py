"""Verify the explicit subnormal witness using only the Python standard library."""

import argparse
from itertools import product
from pathlib import Path


def main(path):
    words = path.read_text().split()
    if len(words) != 12 or len({word[:4] for word in words}) != 12:
        raise ValueError("Expected twelve distinct prefixes")
    if any(len(word) != 7 or set(word) - set("012") or len(set(word[4:])) != 1 for word in words):
        raise ValueError("Expected seven ternary symbols with a constant tail")
    classes = [[word[:4] for word in words if word[-1] == symbol] for symbol in "012"]
    if not all(classes):
        raise ValueError("Expected three nonempty classes")
    table = []
    for point in product("012", repeat=4):
        distances = [min(sum(a != b for a, b in zip(point, center, strict=True))
                         for center in group) for group in classes]
        table.append(sum(distances))
    if max(table) > 5:
        raise ValueError("Subnormal distance sum exceeds five")
    print(f"Verified class sizes {list(map(len, classes))} on {len(table)} points, maximum distance sum {max(table)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", type=Path)
    main(parser.parse_args().code)
