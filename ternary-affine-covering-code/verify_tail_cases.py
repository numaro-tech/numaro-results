"""Verify every fixed repeated-tail CNF with checked SAT refutations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from pysat.card import EncType
from pysat.solvers import Cadical195

from tail_fixed_class import encode, representatives


def signature(words):
    singletons = [0] * len(words)
    all_equal = 0
    all_distinct = 0
    for column in zip(*words, strict=True):
        size = len(set(column))
        if size == 1:
            all_equal += 1
        elif size == len(words):
            all_distinct += 1
        else:
            unique = next(i for i, symbol in enumerate(column) if column.count(symbol) == 1)
            singletons[unique] += 1
    return all_equal, all_distinct, tuple(sorted(singletons))


def audit_orbits():
    words = list(map("".join, product("012", repeat=4)))
    for size in (2, 3):
        exhaustive = {signature(group) for group in combinations(words, size)}
        canonical = {signature(group) for group in representatives(size)}
        if exhaustive != canonical:
            raise RuntimeError(f"Case partition drops a class of size {size}")
    partitions = [(a, b, 11 - a - b) for a in range(2, 12) for b in range(2, a + 1)
                  if 2 <= 11 - a - b <= b]
    return [(partition, group) for partition in partitions
            for group in sorted(set(representatives(partition[-1])))]


def refute(clauses, checker, conflicts=3000000):
    highest = max(abs(literal) for clause in clauses for literal in clause)
    with TemporaryDirectory(prefix="ternary-tail-proof-") as directory:
        cnf = Path(directory) / "decision.cnf"
        proof = Path(directory) / "decision.drat"
        cnf.write_text(f"p cnf {highest} {len(clauses)}\n" +
                       "".join(" ".join(map(str, clause)) + " 0\n" for clause in clauses))
        with Cadical195(bootstrap_with=clauses, with_proof=True) as solver:
            solver.conf_budget(conflicts)
            decision = solver.solve_limited()
            if decision is not False:
                raise RuntimeError(f"No refutation, solver returned {decision}")
            proof.write_text("\n".join(solver.get_proof()) + "\n")
        result = subprocess.run([checker, str(cnf), str(proof), "-t", "60", "-w"],
                                check=True, capture_output=True, text=True, timeout=70)
        if "s VERIFIED" not in result.stdout.replace("\r", "\n").splitlines():
            raise RuntimeError(f"DRAT checker failed: {result.stdout}")
        return {"clauses": len(clauses), "cnf_sha256": sha256(cnf.read_bytes()).hexdigest(),
                "proof_sha256": sha256(proof.read_bytes()).hexdigest(), "status": "verified"}


def verify_case(item, checker):
    case, (sizes, fixed) = item
    _, clauses = encode(sizes[:2], fixed, EncType.seqcounter)
    return {"case": case, "sizes": sizes, "fixed": fixed, **refute(clauses, checker)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checker", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", type=int, nargs="+")
    args = parser.parse_args()
    cases = list(enumerate(audit_orbits(), 1))
    if len(cases) != 52:
        raise RuntimeError(f"Expected 52 cases, got {len(cases)}")
    if args.only is not None:
        cases = [case for case in cases if case[0] in args.only]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        run = partial(verify_case, checker=str(args.checker.resolve()))
        for result in workers.map(run, cases):
            print(json.dumps(result), flush=True)
