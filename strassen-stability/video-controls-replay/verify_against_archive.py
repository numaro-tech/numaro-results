"""Compare regenerated accuracy records and report fresh timing measurements."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("video_gpu_controls", "video_gpu_controls_fp64", "video_gpu_horizon")
OPTIONAL = ("video_gpu_controls_detector", "video_gpu_controls_unified", "video_gpu_controls_resident")


def compare(x, y):
    if isinstance(x, float):
        return math.isclose(x, y, rel_tol=2e-13, abs_tol=0)
    if isinstance(x, dict):
        return y.keys() == x.keys() and all(compare(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(compare(a, b) for a, b in zip(x, y))
    return x == y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail if case or aggregate accuracy differs")
    parser.add_argument("name", nargs="*", default=NAMES)
    args = parser.parse_args()
    matched = True
    for name in args.name:
        assert name in NAMES + OPTIONAL
        before, after = (json.loads((directory / (name + ".json")).read_text())["panels"]
                         for directory in (HERE / "archived", HERE))
        for panel, base in before.items():
            current = after[panel]
            for key in ("fixture", "cases", "summaries", "cpuParity", "aggregates", "changed", "all_parity_cases", "case_checks"):
                if key in base:
                    same = compare(base[key], current[key])
                    matched &= same
                    print(f"{name} {panel} {key} {'match' if same else 'differs'}")
            timing = current.get("batchTimingsMS", current.get("timings_ms_36_case_batch"))
            samples = 11 if name.endswith(("unified", "resident")) else 7
            assert all(len(v["samples"]) == samples and all(x > 0 for x in v["samples"]) for v in timing.values())
            print("  fresh batch medians (ms)", {k: round(v["median"], 4) for k, v in timing.items()})
    if args.strict and not matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
