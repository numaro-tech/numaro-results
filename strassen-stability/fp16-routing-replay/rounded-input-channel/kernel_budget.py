"""Time one full FP16 MPS GEMM and the seven preformed Strassen leaf GEMMs at one depth."""
import json
import platform
import random
import statistics
import time
from pathlib import Path

import torch

from metal import encode, evaluate


@torch.inference_mode()
def measure(n, rng):
    a, b = [torch.randn(n, n, device="mps", dtype=torch.float16) for _ in range(2)]
    left, right = encode(a, b)
    full_out = torch.empty_like(a)
    leaves_out = torch.empty_like(left)
    def full():
        torch.mm(a, b, out=full_out)
    def leaves():
        torch.bmm(left, right, out=leaves_out)
    def whole():
        x, y = encode(a, b)
        torch.bmm(x, y, out=leaves_out)
        return evaluate(leaves_out, False)
    keys = ["full", "leaves", "whole"]
    functions = {"full": full, "leaves": leaves, "whole": whole}
    samples = {key: [] for key in keys}
    for rep in range(16):
        rng.shuffle(keys)
        for key in keys:
            torch.mps.synchronize()
            start = time.perf_counter_ns()
            functions[key]()
            torch.mps.synchronize()
            elapsed_ms = (time.perf_counter_ns()-start)/1e6
            if rep >= 4:
                samples[key].append(elapsed_ms)
    return {"n": n, "samples_ms": samples,
            "median_ms": {key: statistics.median(vals) for key,vals in samples.items()},
            "full_minus_leaves_ms": statistics.median(f-l for f,l in zip(samples["full"],samples["leaves"]))}


if __name__ == "__main__":
    assert torch.backends.mps.is_available()
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(0.12)
    torch.manual_seed(5471)
    rng=random.Random(8221)
    rows=[]
    for n in (1024,2048,4096):
        rows.append(measure(n,rng))
        torch.mps.empty_cache()
        print(n,rows[-1]['median_ms'],rows[-1]['full_minus_leaves_ms'],flush=True)
    data={"torch":torch.__version__, "os":platform.mac_ver()[0], "dtype":"float16", "rows":rows}
    Path(__file__).with_name("kernel-budget.json").write_text(json.dumps(data,indent=2)+"\n")
