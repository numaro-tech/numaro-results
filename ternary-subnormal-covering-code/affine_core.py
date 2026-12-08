"""Screen every nine-word affine two-dimensional core for a two-center completion."""

import argparse
from itertools import product
import json
from pathlib import Path

from one_fewer import masks
from verify import decode, verify


def canonical_cores():
    types = ((1, 0), (0, 1), (1, 1), (1, 2))
    for counts in product(range(8), repeat=4):
        if sum(counts) > 7 or sum(count > 0 for count in counts) < 2:
            continue
        if tuple(sorted(counts, reverse=True)) != counts:
            continue
        zero_columns = 7 - sum(counts)
        columns = [(0, 0)] * zero_columns
        columns += [kind for kind, count in zip(types, counts, strict=True) for _ in range(count)]
        words = [
            "".join(str((a * u + b * v) % 3) for u, v in columns)
            for a, b in product(range(3), repeat=2)
        ]
        if len(set(words)) != 9:
            raise RuntimeError("The generator must have rank two")
        yield zero_columns, counts, words


def complete(holes, balls):
    if not holes:
        return []
    pivot = (holes & -holes).bit_length() - 1
    first_centers = balls[pivot]
    while first_centers:
        bit = first_centers & -first_centers
        first_centers ^= bit
        first_center = bit.bit_length() - 1
        residual = holes & ~balls[first_center]
        if not residual:
            return [first_center]
        second_centers = (1 << len(balls)) - 1
        while residual and second_centers:
            bit = residual & -residual
            residual ^= bit
            second_centers &= balls[bit.bit_length() - 1]
        if second_centers:
            return [first_center, (second_centers & -second_centers).bit_length() - 1]
    return None


def best_completion(holes, balls, core):
    seen = set()
    complements = [~ball for ball in balls]
    best_remaining = holes.bit_count()
    best_pair = []
    for center, complement in enumerate(complements):
        if center in seen:
            continue
        prefix = decode(center, 7)
        seen.update(int("".join(str((int(a) + int(b)) % 3) for a, b in zip(prefix, word, strict=True)), 3)
                    for word in core)
        residual = holes & complement
        for second, other_complement in enumerate(complements):
            score = (residual & other_complement).bit_count()
            if score < best_remaining:
                best_remaining = score
                best_pair = [center, second]
    return best_remaining, best_pair


def main(output, score):
    balls = list(masks(7, 3))
    full = (1 << len(balls)) - 1
    best = full.bit_count()
    for zero_columns, counts, words in canonical_cores():
        covered = 0
        for word in words:
            covered |= balls[int(word, 3)]
        holes = full ^ covered
        if score:
            missing, pair = best_completion(holes, balls, words)
            witnesses = pair if missing == 0 else None
            if missing < best:
                best = missing
                code = sorted(set(words) | {decode(witness, 7) for witness in pair})
                output.write_text("\n".join(code) + "\n")
        else:
            witnesses = complete(holes, balls)
        result = {"zero_columns": zero_columns, "column_type_counts": counts,
                  "uncovered_from_core": holes.bit_count(), "has_completion": witnesses is not None}
        if score:
            result["minimum_uncovered_with_two_additions"] = missing
        if witnesses is not None:
            code = sorted(set(words) | {decode(witness, 7) for witness in witnesses})
            result["cover_histogram"] = verify(code, 7, 3, 11)
            output.write_text("\n".join(code) + "\n")
        print(json.dumps(result), flush=True)
        if witnesses is not None:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    main(args.output, args.score)
