#!/usr/bin/env python3
"""Standalone exact verifier for 5-chromatic unit-distance graphs confined to a disk.

Imports nothing from the search code: it recomputes every claim from the artifact alone.

Usage:
    python3 verify.py GRAPH.txt CX CY R [--colouring COL.txt] [--cnf OUT.cnf] [--quiet]

GRAPH.txt: one vertex per line, 16 integers a_0..a_15 giving the point
    x = (sum_{k<8} a_k b_k)/96,  y = (sum_{k<8} a_{8+k} b_k)/96
with b = (1, sqrt3, sqrt5, sqrt15, sqrt11, sqrt33, sqrt55, sqrt165),
i.e. coordinates in the field K = Q(sqrt3, sqrt5, sqrt11)  (Shukla, arXiv:2611.06269 format).
CX, CY, R: rationals ("7/16", "-1693/5000", "21/20").

Checks, all in exact arithmetic over Z (no floating point in any decision):
  1. the n points are pairwise distinct;
  2. every point lies STRICTLY inside the open disk of centre (CX,CY), radius R;
  3. the claimed edge set is EXACTLY the set of vertex pairs at distance exactly 1
     (every one of the n(n-1)/2 pairs is decided exactly, in integer arithmetic);
  4. the given 5-colouring (if any) is proper, so chi <= 5;
  5. with --cnf, writes the 4-colouring CNF whose unsatisfiability certifies chi >= 5
     (one clause per vertex, four per edge, one triangle fixed to colours 1,2,3).

Decisions of type 2 and 3 are made by exact integer comparison after clearing
denominators: an element of K is  (c_0 + c_1*sqrt3 + ... )/96^2  with integer c_i, and
sign decisions use rational interval bounds on the radicals that are refined until
the sign is determined, so no rounding can change an answer.
"""
import sys, argparse
from fractions import Fraction
from math import isqrt, prod

PRIMES = (3, 5, 11)
NB = 8
DEN = 96
# basis exponent masks: index m <-> product of primes whose bit is set in m
RAD = [prod(PRIMES[i] for i in range(3) if m >> i & 1) for m in range(NB)]
# multiplication table of the basis: b_m * b_n = c * b_{m xor n}
MT = [[(prod(PRIMES[i] for i in range(3) if (m & n) >> i & 1), m ^ n) for n in range(NB)]
      for m in range(NB)]


def isqrt_bounds(num, den, prec=1 << 64):
    """rational lower/upper bound for sqrt(num/den) with error <= 1/prec"""
    # sqrt(num/den) = sqrt(num*den)/den
    t = num * den * prec * prec
    r = isqrt(t)
    lo = Fraction(r, den * prec)
    hi = Fraction(r + 1, den * prec)
    return lo, hi


def sign_of(coeffs):
    """Exact sign of sum_m coeffs[m]*sqrt(RAD[m]) with integer (or Fraction) coeffs."""
    if all(c == 0 for c in coeffs):
        return 0
    prec = 1 << 32
    for _ in range(12):
        lo = Fraction(0); hi = Fraction(0)
        for m, c in enumerate(coeffs):
            if c == 0:
                continue
            if RAD[m] == 1:
                lo += c; hi += c
                continue
            l, h = isqrt_bounds(RAD[m], 1, prec)
            if c > 0:
                lo += c * l; hi += c * h
            else:
                lo += c * h; hi += c * l
        if lo > 0:
            return 1
        if hi < 0:
            return -1
        prec <<= 32
    raise RuntimeError("could not decide sign exactly (value may be 0 with cancellation)")


def kmul(u, v):
    """product of two K-elements given in the 8-dim basis (integer/Fraction coeffs)"""
    out = [0] * NB
    for m in range(NB):
        if u[m]:
            for n in range(NB):
                if v[n]:
                    c, r = MT[m][n]
                    out[r] += c * u[m] * v[n]
    return out


def ksq(u):
    return kmul(u, u)


def load_graph(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        a = [int(t) for t in line.replace(',', ' ').split()]
        if len(a) != 16:
            raise SystemExit(f"bad line (expected 16 ints): {line[:60]}")
        rows.append(a)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('graph'); ap.add_argument('cx'); ap.add_argument('cy'); ap.add_argument('R')
    ap.add_argument('--colouring'); ap.add_argument('--cnf'); ap.add_argument('--edges')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()
    say = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))

    A = load_graph(args.graph)
    n = len(A)
    say(f"vertices {n}")

    # 1. distinct
    if len({tuple(r) for r in A}) != n:
        raise SystemExit("FAIL: duplicate vertices")
    say("all vertices distinct: OK")

    # 2. strictly inside the open disk
    cx = Fraction(args.cx); cy = Fraction(args.cy); R = Fraction(args.R)
    worst = None
    for a in A:
        # (x - cx) = (sum a_k b_k - 96 cx)/96 ; work with numerators over 96
        dx = [Fraction(a[k]) for k in range(NB)];  dx[0] -= DEN * cx
        dy = [Fraction(a[NB + k]) for k in range(NB)]; dy[0] -= DEN * cy
        q = [p + r for p, r in zip(ksq(dx), ksq(dy))]          # 96^2 * |p-c|^2
        q[0] -= (DEN * DEN) * R * R
        s = sign_of(q)
        if s >= 0:
            raise SystemExit("FAIL: a vertex is not strictly inside the disk")
    say(f"all vertices strictly inside the open disk centre ({cx},{cy}) radius {R}: OK")

    # 3. exact edge set: decide all pairs
    edges = []
    target = DEN * DEN
    for i in range(n):
        ai = A[i]
        for j in range(i + 1, n):
            aj = A[j]
            d = [ai[k] - aj[k] for k in range(16)]
            q = [p + r for p, r in zip(ksq(d[:NB]), ksq(d[NB:]))]
            if q[0] == target and all(t == 0 for t in q[1:]):
                edges.append((i, j))
    say(f"edges at distance exactly 1: {len(edges)}")
    if args.edges:
        with open(args.edges, 'w') as f:
            f.write(f"p edge {n} {len(edges)}\n")
            for u, v in edges:
                f.write(f"e {u+1} {v+1}\n")

    # 4. proper 5-colouring
    if args.colouring:
        col = [int(t) for t in open(args.colouring).read().split()]
        if len(col) != n:
            raise SystemExit("FAIL: colouring length mismatch")
        if not all(0 <= c <= 4 for c in col):
            raise SystemExit("FAIL: colouring uses more than 5 colours")
        bad = [(u, v) for u, v in edges if col[u] == col[v]]
        if bad:
            raise SystemExit(f"FAIL: colouring improper on {len(bad)} edges")
        say(f"proper colouring with {len(set(col))} colours: OK  => chi <= {len(set(col))}")

    # 5. the 4-colouring CNF
    if args.cnf:
        X = lambda v, c: 4 * v + c + 1
        cls = [[X(v, c) for c in range(4)] for v in range(n)]
        for (u, v) in edges:
            for c in range(4):
                cls.append([-X(u, c), -X(v, c)])
        adj = [[] for _ in range(n)]
        for u, v in edges:
            adj[u].append(v); adj[v].append(u)
        S = [set(a) for a in adj]
        tri = None
        for u in range(n):
            for v in adj[u]:
                if v < u:
                    continue
                for w in adj[v]:
                    if w > v and w in S[u]:
                        tri = (u, v, w); break
                if tri: break
            if tri: break
        if tri:
            for i, v in enumerate(tri):
                cls.append([X(v, i)])
        with open(args.cnf, 'w') as f:
            f.write(f"p cnf {4*n} {len(cls)}\n")
            f.write("".join(" ".join(map(str, c)) + " 0\n" for c in cls))
        say(f"wrote {args.cnf} ({len(cls)} clauses, triangle {tri} fixed to colours 1,2,3)")
        say("UNSAT of this formula certifies chi >= 5.")
    say("ALL CHECKS PASSED")


if __name__ == '__main__':
    main()
