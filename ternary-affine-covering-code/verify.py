"""Verify a ternary covering code against every word in its ambient space."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path


def hamming(first, second):
    return sum(a != b for a, b in zip(first, second, strict=True))


def decode(index, length):
    return "".join(str(index // 3 ** p % 3) for p in reversed(range(length)))


def verify(words, length, radius, limit):
    if not 0 < len(words) <= limit or len(set(words)) != len(words):
        raise ValueError(f"Expected at most {limit} distinct codewords")
    if any(len(word) != length or set(word) - set("012") for word in words):
        raise ValueError(f"Expected {length} symbols from 0, 1, and 2 per word")
    histogram = Counter(
        min(hamming(point, word) for word in words)
        for point in product("012", repeat=length)
    )
    if max(histogram) > radius:
        raise ValueError(f"Coverage failed. Nearest-distance histogram {dict(sorted(histogram.items()))}")
    return dict(sorted(histogram.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int)
    parser.add_argument("radius", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("code", type=Path)
    args = parser.parse_args()
    words = args.code.read_text().split()
    histogram = verify(words, args.length, args.radius, args.limit)
    print(f"Verified {len(words)} codewords, {sum(histogram.values())} points, radius {max(histogram)}")
    print(f"Nearest-distance histogram {histogram}")
