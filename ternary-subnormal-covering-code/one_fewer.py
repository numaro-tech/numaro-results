"""Exhaust every move that drops two seed centers and inserts one center."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

from verify import decode, verify


def masks(length, radius):
    size = 3 ** length
    places = [3 ** position for position in range(length - 1, -1, -1)]
    changes = [
        (positions, alternatives)
        for count in range(radius + 1)
        for positions in combinations(range(length), count)
        for alternatives in product((1, 2), repeat=count)
    ]
    for point in range(size):
        digits = [(point // place) % 3 for place in places]
        deltas = [[((digit + change) % 3 - digit) * place for change in (1, 2)]
                  for digit, place in zip(digits, places, strict=True)]
        mask = 0
        for positions, alternatives in changes:
            offset = sum(deltas[position][shift - 1] for position, shift in
                         zip(positions, alternatives, strict=True))
            mask |= 1 << (point + offset)
        yield mask


def scan(seed_path, radius, output):
    seed = seed_path.read_text().split()
    length = len(seed[0])
    verify(seed, length, radius, len(seed))
    centers = [int(word, 3) for word in seed]
    all_masks = list(masks(length, radius))
    full = (1 << len(all_masks)) - 1
    best_missing = len(all_masks)
    best_words = []
    best_removed = []
    best_added = None

    for removed in combinations(centers, 2):
        kept = set(centers) - set(removed)
        covered = 0
        for center in kept:
            covered |= all_masks[center]
        holes = full ^ covered
        for added, cover in enumerate(all_masks):
            if added in kept:
                continue
            missing = (holes & ~cover).bit_count()
            if missing < best_missing:
                best_missing = missing
                best_words = sorted(kept | {added})
                best_removed = removed
                best_added = added

    words = [decode(word, length) for word in best_words]
    if best_missing == 0:
        verify(words, length, radius, len(seed) - 1)
    output.write_text("\n".join(words) + "\n")
    print(json.dumps({
        "seed": str(seed_path),
        "remaining_uncovered": best_missing,
        "removed": [decode(word, length) for word in best_removed],
        "added": decode(best_added, length),
        "best_candidate": str(output),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("radius", type=int)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    scan(arguments.seed, arguments.radius, arguments.output)
