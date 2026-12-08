"""Expand integer weights and core words for the independent exhaustive verifier."""
import json
from itertools import product
import sys


def main():
    points = list(product(range(3), repeat=7))
    cached = {}
    for case, line in enumerate(sys.stdin):
        row = json.loads(line)
        directions = tuple(row["directions"])
        if directions not in cached:
            zeros = 7 - sum(directions)
            groups = {}
            reps = []
            for i, x in enumerate(points):
                key = [sum(a != 0 for a in x[:zeros])]
                offset = zeros
                for n in directions:
                    key.append(tuple(sorted(x[offset:offset+n])))
                    offset += n
                reps.append(groups.setdefault(tuple(key), i))
            cached[directions] = reps
        weights = {int(i): w for i, w in row["orbit_weights"].items()}
        centers = list(map(lambda word: int(word, 3), row["centers"]))
        print(case, len(centers), *centers, *(weights.get(i, 0) for i in cached[directions]))


if __name__ == "__main__":
    main()
