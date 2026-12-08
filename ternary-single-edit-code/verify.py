"""Verify a codebook by Levenshtein distance and explicit channel decoding."""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys


def edit(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = row
    return previous[-1]


def edited(word):
    for i in range(7):
        for symbol in "012":
            yield word[:i] + symbol + word[i:]
    for i in range(6):
        yield word[:i] + word[i+1:]
        for symbol in "012":
            yield word[:i] + symbol + word[i+1:]


def verify(path):
    code = Path(path).read_text().split()
    if not code or any(len(w) != 6 or not set(w) <= set("012") for w in code):
        raise ValueError("Expected six-symbol ternary words")
    distances = Counter(edit(a, b) for a, b in combinations(code, 2))
    if any(d < 3 for d in distances):
        raise ValueError("Two codewords have edit distance at most two")
    decoder = {}
    for w in code:
        for y in edited(w):
            if decoder.setdefault(y, w) != w:
                raise ValueError(f"Ambiguous received string {y}")
    print("Words", len(code), "pairwise distances", sorted(distances.items()),
          "received lengths", sorted(Counter(map(len, decoder)).items()))
    return len(code)


def graph():
    words = ["".join(w) for w in product("012", repeat=6)]
    expected = [(i, j) for i, a in enumerate(words) for j in range(i+1, len(words))
                if edit(a, words[j]) < 3]
    generated = [tuple(map(int, line.split())) for line in Path("conflicts.txt").read_text().splitlines()]
    if expected != generated or len(expected) != 33834:
        raise ValueError("Channel graph and independent Levenshtein graph disagree")
    for i, j in combinations(range(243), 2):
        d = edit(words[i][1:], words[j][1:])
        for initial in range(3):
            offset = 243 * initial
            if edit(words[offset+i], words[offset+j]) != d:
                raise ValueError("Common-prefix distance mismatch")
    print("All 265356 pair decisions agree; common-prefix distances independently checked.")


if __name__ == "__main__":
    if "--graph" in sys.argv:
        graph()
    for name in sys.argv[1:]:
        if name != "--graph":
            verify(name)
