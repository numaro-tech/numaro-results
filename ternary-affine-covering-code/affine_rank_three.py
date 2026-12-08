"""Enumerate all embeddings of ternary affine dimension three into length seven."""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
import json

import numpy as np


def normalized(v):
    scale = next((x for x in v if x), 1)
    return tuple((scale * x) % 3 for x in v)


def types():
    columns = sorted({normalized(v) for v in product(range(3), repeat=3)})
    maps = []
    for transform in (lambda x,y,z: (y,x,z), lambda x,y,z: (y,z,x),
                      lambda x,y,z: ((x+y)%3,y,z), lambda x,y,z: ((2*x)%3,y,z)):
        maps.append([columns.index(normalized(transform(*v))) for v in columns])
    visited = set()
    for rep in combinations_with_replacement(range(len(columns)),7):
        if rep in visited: continue
        visited.add(rep)
        todo = [rep]
        orbit = 0
        while todo:
            cols = todo.pop()
            orbit += 1
            for m in maps:
                nxt = tuple(sorted(m[i] for i in cols))
                if nxt not in visited:
                    visited.add(nxt)
                    todo.append(nxt)
        yield tuple(columns[i] for i in rep), orbit


def feasible(masks, budget, chosen=0):
    if not masks:
        return chosen
    if budget == 0:
        return None
    pivot = masks[0]
    while pivot:
        bit = pivot & -pivot
        pivot ^= bit
        tail = feasible([m for m in masks if not m & bit], budget-1, chosen|bit)
        if tail is not None:
            return tail
    return None


def main():
    points = np.array(list(product(range(3), repeat=7)), dtype=int)
    indices = np.array(list(product(range(3), repeat=3)), dtype=int)
    bits = 1 << np.arange(27)
    for cols, orbit in types():
        words = (indices @ np.array(cols).T) % 3
        if len(np.unique(words, axis=0)) < 27: continue
        valid = np.count_nonzero(points[:, None] != words, axis=-1) <= 3
        min_size = int(valid.sum(axis=1).min())
        row = dict(columns=cols, orbit=orbit, min_ball_section=min_size)
        if min_size >= 3:
            masks = sorted(set((valid @ bits).tolist()),key=lambda x:(x.bit_count(),x))
            minimal = []
            for m in masks:
                if not any((old & m) == old for old in minimal): minimal.append(m)
            result = feasible(minimal,11)
            row['minimal_clauses'] = len(minimal)
            row['witness'] = None if result is None else [''.join(map(str,w)) for i,w in enumerate(words) if result>>i&1]
        print(json.dumps(row),flush=True)


if __name__ == '__main__':
    main()
