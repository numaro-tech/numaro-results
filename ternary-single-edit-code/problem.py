"""Finite single-edit channel and its conflict graph."""
import itertools
from collections import defaultdict
from pathlib import Path

alphabet = '012'
words = [''.join(w) for w in itertools.product(alphabet, repeat=6)]


def outputs(w):
    received = {w}
    for i in range(len(w)):
        received.add(w[:i] + w[i+1:])
        received.update(w[:i] + c + w[i+1:] for c in alphabet)
    for i in range(len(w) + 1):
        received.update(w[:i] + c + w[i:] for c in alphabet)
    return received


def edges():
    origins = defaultdict(list)
    for i,w in enumerate(words):
        for y in outputs(w):
            origins[y].append(i)
    return sorted({pair for group in origins.values() for pair in itertools.combinations(group, 2)})


def check(code):
    assert len(set(code)) == len(code) and all(w in words for w in code)
    owner = {}
    for w in code:
        for y in outputs(w):
            if y in owner:
                raise ValueError((owner[y], w, y))
            owner[y] = w
    return {n: sum(len(y)==n for y in owner) for n in (5,6,7)}


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 2:
        code = Path(sys.argv[1]).read_text().split()
        print(len(code), 'valid words;', check(code), 'distinct received strings by length')
    else:
        pairs = edges()
        assert len(pairs) == 33834
        Path('conflicts.txt').write_text(''.join(f'{a} {b}\n' for a,b in pairs))
        print(len(words), 'words;', len(words)*(len(words)-1)//2, 'pairs;', len(pairs), 'conflicts')
