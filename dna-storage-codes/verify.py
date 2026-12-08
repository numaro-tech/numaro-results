#!/usr/bin/env python3
"""verify_standalone.py -- INDEPENDENT, self-contained referee for DNA codes.

Re-checks, from scratch (no project imports), that a list of DNA codewords is a
valid code under a stated constraint set:
  - all length n, over {A,C,G,T}
  - constant GC-content: #{C,G} == w  for every word  (or within [w_lo, w_hi])
  - no-runlength (optional): no two adjacent bases equal
  - Hamming distance >= d between every pair of DISTINCT codewords
  - reverse-complement (optional): Hamming(x, RC(y)) >= d for ALL ordered pairs
    x,y (including x==y), with complement A<->T, C<->G then reverse.

Usage:
    python verify_standalone.py code.json
where code.json = {"n":..,"d":..,"w":.. or "w_lo"/"w_hi":..,"nl":bool,"rc":bool,
                   "words":["ACGT...", ...]}
Exit code 0 and prints "VALID ... M=<size>" iff the code is valid.
"""
import json
import sys

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def rc(s):
    return "".join(COMP[c] for c in reversed(s))


def gc(s):
    return sum(1 for c in s if c in ("C", "G"))


def ham(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def verify(spec):
    words = [w.strip().upper() for w in spec["words"]]
    n = int(spec["n"]); d = int(spec["d"])
    nl = bool(spec.get("nl", False)); rcc = bool(spec.get("rc", False))
    if "w" in spec and spec["w"] is not None:
        w_lo = w_hi = int(spec["w"])
    else:
        w_lo = int(spec.get("w_lo")); w_hi = int(spec.get("w_hi"))
    errs = []
    # well-formed + distinct
    if len(set(words)) != len(words):
        errs.append("duplicate codewords")
    for w in words:
        if len(w) != n or any(c not in "ACGT" for c in w):
            errs.append(f"malformed: {w}")
    # per-word
    for w in words:
        g = gc(w)
        if not (w_lo <= g <= w_hi):
            errs.append(f"GC out of [{w_lo},{w_hi}]: {w} (gc={g})")
        if nl and any(w[i] == w[i - 1] for i in range(1, n)):
            errs.append(f"homopolymer run: {w}")
        if rcc and ham(w, rc(w)) < d:
            errs.append(f"self-RC distance < d: {w} (dist={ham(w, rc(w))})")
    # pairwise Hamming
    m = len(words)
    for i in range(m):
        for j in range(i + 1, m):
            h = ham(words[i], words[j])
            if h < d:
                errs.append(f"HD<{d}: {words[i]} vs {words[j]} (={h})")
    # reverse-complement pairwise
    if rcc:
        rcw = [rc(w) for w in words]
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                h = ham(words[i], rcw[j])
                if h < d:
                    errs.append(f"RC dist<{d}: {words[i]} vs RC({words[j]})={rcw[j]} (={h})")
    return errs


def main():
    spec = json.load(open(sys.argv[1]))
    errs = verify(spec)
    cons = []
    if "w" in spec and spec["w"] is not None:
        cons.append(f"GC=={spec['w']}")
    else:
        cons.append(f"GC in [{spec.get('w_lo')},{spec.get('w_hi')}]")
    if spec.get("nl"):
        cons.append("no-runlength")
    cons.append(f"Hamming>={spec['d']}")
    if spec.get("rc"):
        cons.append("reverse-complement")
    if errs:
        print(f"INVALID: {len(errs)} violation(s). First few:")
        for e in errs[:8]:
            print("  -", e)
        sys.exit(1)
    print(f"VALID  n={spec['n']} d={spec['d']}  constraints: {', '.join(cons)}  "
          f"M={len(spec['words'])}")
    sys.exit(0)


if __name__ == "__main__":
    main()
