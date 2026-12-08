"""Replay the finite decision using only Python and a C++17 or Rust compiler."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXPECTED = {12: 22_662_864, 13: 410_768, 14: 2_814, 15: 39}


def run(args, cwd):
    return subprocess.run(args, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("cpp", "rust"), default="cpp")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--slices", type=int, nargs="+", choices=tuple(EXPECTED),
                        default=list(EXPECTED), help="largest first-symbol multiplicities to check")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    if not __debug__:
        raise RuntimeError("Run without Python assertion optimization to check all receipts")
    if len((ROOT / "code35.txt").read_text().split()) != 35:
        raise ValueError("The claimed lower-bound witness must contain exactly 35 words")
    slices = sorted(set(args.slices), reverse=True)
    with tempfile.TemporaryDirectory(prefix="ternary-edit-") as tmp:
        cwd = Path(tmp)
        for name, extra in (("problem.py", []), ("verify.py", ["--graph", ROOT / "code35.txt"]),
                            ("suffix_bound.py", [])):
            print(run([sys.executable, ROOT / name, *extra], cwd), end="", flush=True)

        executable = cwd / "search"
        if args.engine == "cpp":
            run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                 ROOT / "search.cpp", "-o", executable], cwd)
        else:
            run(["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native",
                 ROOT / "audit.rs", "-o", executable], cwd)

        def decide(r, shard, parts):
            command = ([executable, str(r), str(shard), str(parts)] if args.engine == "cpp" else
                       [executable, "36", str(r), str(shard), str(parts)])
            lines = run(command, cwd).splitlines()
            receipt = lines[-1]
            if "FOUND" in receipt or "found=true" in receipt:
                for file in cwd.glob("*witness*"):
                    print(run([sys.executable, ROOT / "verify.py", file], cwd), end="")
                    print(file.read_text(), flush=True)
                raise SystemExit("36-WORD WITNESS FOUND")
            if args.engine == "cpp":
                expected = f"exhausted r={r} shard {shard}/{parts} "
            else:
                expected = f"target=36 largest={r} shard={shard}/{parts} "
                assert receipt.endswith("found=false"), receipt
            assert receipt.startswith(expected), receipt
            print(receipt, flush=True)
            return int(re.search(r"\bchecked=(\d+)", receipt)[1])

        for r in slices:
            parts = args.workers if r == 12 else 1
            with concurrent.futures.ThreadPoolExecutor(max_workers=parts) as pool:
                runs = [pool.submit(decide, r, i, parts) for i in range(parts)]
                count = sum(f.result() for f in runs)
            assert count == EXPECTED[r], (r, count)
        if set(slices) == set(EXPECTED):
            print("Exhaustive decision: no 36-word code. Verified 35-word code; optimum 35.")
        else:
            print("Restricted replay complete for multiplicities", slices)


if __name__ == "__main__":
    main()
