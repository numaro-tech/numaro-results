"""Exhaust the orbit representatives of the smallest repeated-tail class."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from pathlib import Path
from time import monotonic

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from pysat.solvers import Cadical195, Glucose4

from verify import hamming, verify


def representatives(size):
    if size == 2:
        yield from [("0000", "1" * distance + "0" * (4 - distance)) for distance in range(1, 5)]
        return
    for a, b, c in product(range(5), repeat=3):
        if not (a <= b <= c and a + b + c <= 4):
            continue
        for different in range(5 - a - b - c):
            equal = 4 - a - b - c - different
            columns = ["011"] * a + ["010"] * b + ["001"] * c + ["012"] * different + ["000"] * equal
            rows = tuple(sorted("".join(row) for row in zip(*columns, strict=True)))
            if len(set(rows)) == 3:
                yield rows


def encode(sizes, fixed, encoding):
    prefixes = list(map("".join, product("012", repeat=4)))
    pool = IDPool()
    ids = {(prefix, symbol): pool.id((prefix, symbol)) for prefix in prefixes for symbol in "01"}
    clauses = []
    for symbol, count in zip("01", sizes, strict=True):
        variables = [ids[prefix, symbol] for prefix in prefixes]
        clauses += CardEnc.equals(lits=variables, bound=count, encoding=encoding, vpool=pool).clauses
    if fixed == ("0000", "1111", "2222"):
        # Coordinate and simultaneous alphabet permutations preserve the fixed class.
        clauses.append([ids[prefix, "0"] for prefix in ("0000", "0001", "0011", "0012")])

    requirements = set()
    for point in prefixes:
        fixed_distance = min(hamming(point, center) for center in fixed)
        neighbors = [set() for _ in range(4)]
        for prefix in prefixes:
            distance = hamming(point, prefix)
            for cap in range(distance, 4):
                neighbors[cap].add(prefix)
        for a in range(4):
            for b in range(4 - a):
                if 3 - a - b >= fixed_distance:
                    continue
                requirements.add(sum(1 << (ids[prefix, "0"] - 1) for prefix in neighbors[a]) |
                                 sum(1 << (ids[prefix, "1"] - 1) for prefix in neighbors[b]))
    minimal = []
    for mask in sorted(requirements, key=lambda value: (value.bit_count(), value)):
        if any(mask & simpler == simpler for simpler in minimal):
            continue
        minimal.append(mask)
        coverage = []
        while mask:
            low = mask & -mask
            coverage.append(low.bit_length())
            mask ^= low
        clauses.append(coverage)
    return ids, clauses


def solve(case, output, budget, independent):
    index, sizes, fixed = case
    first, second = sizes[:2]
    encoding = EncType.cardnetwrk if independent else EncType.seqcounter
    ids, clauses = encode((first, second), fixed, encoding)
    engine = Glucose4 if independent else Cadical195
    started = monotonic()
    with engine(bootstrap_with=clauses) as solver:
        solver.conf_budget(budget)
        verdict = solver.solve_limited()
        answer = {"case": index, "sizes": sizes, "fixed": fixed, "status": verdict,
                  "seconds": monotonic() - started, "stats": solver.accum_stats()}
        if verdict:
            flags = set(solver.get_model())
            words = sorted([prefix + "222" for prefix in fixed] +
                           [prefix + symbol * 3 for (prefix, symbol), flag in ids.items() if flag in flags])
            answer["coverage"] = verify(words, 7, 3, 11)
            witness = output / f"fixed-class-{index}.txt"
            witness.write_text("\n".join(words) + "\n")
            answer["witness"] = str(witness)
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--conflicts", type=int, default=100000)
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    cases = [(sizes, fixed) for sizes in [(7, 2, 2), (6, 3, 2), (5, 4, 2), (5, 3, 3), (4, 4, 3)]
             for fixed in sorted(set(representatives(sizes[-1])))]
    selected = [(index, sizes, fixed) for index, (sizes, fixed) in enumerate(cases, 1)
                if args.only is None or index in args.only]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        run = partial(solve, output=args.output, budget=args.conflicts, independent=args.independent)
        for result in workers.map(run, selected):
            print(json.dumps(result), flush=True)
