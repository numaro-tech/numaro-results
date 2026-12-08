"""Standalone independent verifier for the codes in this deliverable.

Self-contained (no project imports). Brute-force O(M^2) pairwise checks -- a
DIFFERENT code path from the search tooling that produced the codes, so a PASS
here is genuine independent confirmation.

Usage:
    python3 verify.py            # verify every codes/*.json, print a table
    python3 verify.py <file>     # verify one file

Two object types are handled:
  cwcode_{n}_{d}_{w}.json          binary constant-weight A(n,d,w)
  dcwcode_{w1}_{n1}_{w2}_{n2}_{d}.json  doubly-constant-weight T(w1,n1,w2,n2,d)
"""
import glob
import json
import os
import sys


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def verify_cw(cw, n, d, w):
    """binary constant-weight: length n, weight exactly w, pairwise distance>=d."""
    seen = set()
    for c in cw:
        t = tuple(c)
        if len(t) != n:
            return False, f"length {len(t)} != {n}"
        if any(x not in (0, 1) for x in t):
            return False, "non-binary entry"
        if sum(t) != w:
            return False, f"weight {sum(t)} != {w}"
        if t in seen:
            return False, "duplicate codeword"
        seen.add(t)
    lst = list(seen)
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if hamming(lst[i], lst[j]) < d:
                return False, f"pair distance < {d}"
    return True, len(lst)


def verify_dcw(cw, w1, n1, w2, n2, d):
    """doubly-constant-weight: first n1 coords weight w1, next n2 coords weight w2,
    pairwise distance >= d."""
    n = n1 + n2
    seen = set()
    for c in cw:
        t = tuple(c)
        if len(t) != n:
            return False, f"length {len(t)} != {n}"
        if any(x not in (0, 1) for x in t):
            return False, "non-binary entry"
        if sum(t[:n1]) != w1:
            return False, f"first-block weight {sum(t[:n1])} != {w1}"
        if sum(t[n1:]) != w2:
            return False, f"second-block weight {sum(t[n1:])} != {w2}"
        if t in seen:
            return False, "duplicate codeword"
        seen.add(t)
    lst = list(seen)
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if hamming(lst[i], lst[j]) < d:
                return False, f"pair distance < {d}"
    return True, len(lst)


def verify_file(path):
    d = json.load(open(path))
    base = os.path.basename(path)
    if base.startswith("dcwcode_"):
        ok, info = verify_dcw(d["codewords"], d["w1"], d["n1"], d["w2"], d["n2"], d["d"])
        label = f"T({d['w1']},{d['n1']},{d['w2']},{d['n2']},{d['d']})"
        ref = f"upper_bound={d.get('upper_bound')}"
        beats = None  # dcw has no lower-bound table to beat -> "fill"
    else:
        ok, info = verify_cw(d["codewords"], d["n"], d["d"], d["w"])
        label = f"A({d['n']},{d['d']},{d['w']})"
        ref = f"table_lb={d.get('table_lb')}"
        beats = ok and isinstance(info, int) and info > d.get("table_lb", 10 ** 9)
    size_ok = ok and info == d["size"]
    return size_ok, label, info, d["size"], ref, beats


def main():
    args = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    files = args if args else sorted(glob.glob(os.path.join(here, "codes", "*.json")))
    n_ok = n_bad = 0
    beats = []
    for path in files:
        size_ok, label, info, claimed, ref, is_beat = verify_file(path)
        status = "OK" if size_ok else "*** FAIL ***"
        if size_ok:
            n_ok += 1
        else:
            n_bad += 1
        if is_beat:
            beats.append((label, claimed, ref))
        tag = "  <== BEATS TABLE" if is_beat else ""
        print(f"  {os.path.basename(path):40s} {label:16s} size={claimed} verified={info} {ref} {status}{tag}")
    print(f"\n{n_ok} OK, {n_bad} FAILED out of {len(files)}")
    if beats:
        print(f"\n{len(beats)} verified code(s) EXCEED the frozen Brouwer table value:")
        for label, sz, ref in beats:
            print(f"   {label}: ours={sz}  ({ref})")
    if n_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
