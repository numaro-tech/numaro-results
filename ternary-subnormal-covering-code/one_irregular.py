"""Screen eleven-center covers with one nonconstant three-symbol tail."""

import argparse
from itertools import product
import json
from pathlib import Path

from pysat.card import CardEnc, EncType
from pysat.solvers import Cadical195

from verify import hamming, verify


def build(tail):
    alphabet = "012"
    prefixes = list(map("".join, product(alphabet, repeat=4)))
    maxima = {}
    for symbols in product(alphabet, repeat=3):
        counts = tuple(symbols.count(a) for a in alphabet)
        maxima[counts] = max(maxima.get(counts, 0), hamming(symbols, tail))
    flags = {(prefix, symbol): 1 + 3 * index + a
             for index, prefix in enumerate(prefixes) for a, symbol in enumerate(alphabet)}
    clauses = CardEnc.equals(list(flags.values()), 10, encoding=EncType.seqcounter).clauses
    clauses.append([flags["1" * i + "0" * (4 - i), "2"] for i in range(5)])
    for point in prefixes:
        weights = {prefix: hamming(point, prefix) for prefix in prefixes}
        for counts, distance in maxima.items():
            if weights["0000"] + distance <= 3:
                continue
            clauses.append([flags[prefix, symbol] for prefix in prefixes
                            for symbol, count in zip(alphabet, counts, strict=True)
                            if weights[prefix] <= count])
    return flags, clauses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tail", choices=["001", "012"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--conflicts", type=int, default=300000)
    parser.add_argument("--checker", type=Path)
    args = parser.parse_args()
    flags, clauses = build(args.tail)
    if args.checker:
        from verify_tail_cases import refute

        print(json.dumps({"exception": "0000" + args.tail, **refute(
            clauses, str(args.checker.resolve()), args.conflicts)}, indent=2))
        raise SystemExit(0)
    with Cadical195(bootstrap_with=clauses) as solver:
        solver.conf_budget(args.conflicts)
        status = solver.solve_limited()
        result = {"exception": "0000" + args.tail, "status": status, "stats": solver.accum_stats()}
        if status:
            selected = set(solver.get_model())
            words = sorted(["0000" + args.tail] + [prefix + symbol * 3
                           for (prefix, symbol), flag in flags.items() if flag in selected])
            result["cover_histogram"] = verify(words, 7, 3, 11)
            args.output.write_text("\n".join(words) + "\n")
        print(json.dumps(result, indent=2))
