"""Evaluate the archived three-level Horizon against paired Apple GPU GEMM."""
import ctypes
import hashlib
import json
import platform
import random
import statistics
import time

import numpy as np
import torch

from horizon_accuracy import HERE, R, compile_kernel, exact_scheme, serial, tables
from paired_shear import prepare
from video_match import neighbor_pairs, video

METHODS = ("gpu_gemm_raw", "gpu_gemm_shear", "gpu_horizon_raw", "gpu_horizon_shear")
FIXTURES = {
    "original": ("video-fixture.npz", "21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6"),
    "fresh": ("video_match-fixture.npz", "e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def coefficients(witness):
    terms = (R / "horizon-base-terms.json").read_bytes()
    return [np.ascontiguousarray(np.stack(group), dtype=np.float32) for group in zip(*[
        tables(serial(exact_scheme(scheme, terms))) for scheme in witness["schemes"]
    ])]


def indices(witness):
    nodes = [(witness["roots"]["3"], np.arange(27), np.arange(27))]
    schemes, permutation, restore = [], [], []
    for side in (27, 9, 3):
        specs = [witness["nodes"][node] for node, _, _ in nodes]
        def array(values):
            return np.ascontiguousarray(values, dtype=np.uint32)
        schemes.append(array([spec["scheme"] for spec in specs]))
        restore.append(array([[np.argsort(p), np.argsort(q)] for _, p, q in nodes]))
        if side > 3:
            children = [spec["children"] for spec in specs]
            permutation.append(array([[[np.argsort(p), np.argsort(q)] for _, p, q in edges]
                                      for edges in children]))
            nodes = [edge for edges in children for edge in edges]
    return schemes, permutation, restore


class Horizon:
    def __init__(self, witness, cases):
        u, v, w = coefficients(witness)
        self.lib = ctypes.CDLL(str(HERE / "video_gpu_horizon.dylib"))
        pointer = ctypes.c_void_p
        self.lib.horizon_create.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint] + [pointer]*6
        self.lib.horizon_create.restype = pointer
        self.lib.horizon_run.argtypes = [pointer]*4
        self.lib.horizon_run.restype = ctypes.c_bool
        self.lib.horizon_destroy.argtypes = [pointer]
        self.lib.horizon_destroy.restype = None
        index_groups = indices(witness)
        groups = [(pointer*len(arrays))(*(a.ctypes.data for a in arrays)) for arrays in index_groups]
        self.handle = self.lib.horizon_create((HERE / "video_gpu_horizon.metal").read_bytes(),
            cases, len(u), u.ctypes.data, v.ctypes.data, w.ctypes.data, *groups)
        assert self.handle, "Metal library/pipeline compilation failed"
        self.cases = cases

    def __call__(self, a, b):
        assert all(v.shape == (self.cases, 27, 27) and v.dtype == np.float32 and v.flags.c_contiguous
                   for v in (a, b))
        out = np.empty_like(a)
        assert self.lib.horizon_run(self.handle, a.ctypes.data, b.ctypes.data, out.ctypes.data)
        return out

    def close(self):
        self.lib.horizon_destroy(self.handle)


def transform(a, b):
    pairs = [neighbor_pairs(x, y)[0] for x, y in zip(a, b)]
    x, y, correction = map(np.stack, zip(*(prepare(aa, bb, matches, "shear")
                                          for aa, bb, matches in zip(a, b, pairs))))
    return x, y, correction, list(map(len, pairs))


def gemm(a, b):
    return (torch.tensor(a, device="mps") @ torch.tensor(b, device="mps")).cpu().numpy()


def invoke(method, a, b, gpu):
    if method.endswith("_shear"):
        a, b, correction, _ = transform(a, b)
    output = gpu(a, b) if "horizon" in method else gemm(a, b)
    if method.endswith("_shear"):
        output = (output.astype(np.float64) + correction).astype(np.float32)
    return output


def compare(gpu, cpu):
    assert np.isfinite(gpu).all() and np.isfinite(cpu).all()
    return dict(entries=gpu.size,
                bitwiseMatches=int(np.count_nonzero(gpu.view(np.uint32) == cpu.view(np.uint32))),
                valueMatches=int(np.count_nonzero(gpu == cpu)),
                maxAbsDelta=float(np.max(np.abs(gpu.astype(np.float64) - cpu))))


def summary(rows):
    return {method: dict(
        meanPeak=statistics.mean(x["methods"][method]["peak"] for x in rows),
        maxPeak=max(x["methods"][method]["peak"] for x in rows),
        meanFrobenius=statistics.mean(x["methods"][method]["frobenius"] for x in rows),
        meanCorrectlyRoundedFraction=statistics.mean(x["methods"][method]["correctlyRoundedFraction"] for x in rows),
        lowerPeakVsRawHorizon=sum(x["methods"][method]["peak"] < x["methods"]["gpu_horizon_raw"]["peak"] for x in rows),
        lowerPeakVsShearedGemm=sum(x["methods"][method]["peak"] < x["methods"]["gpu_gemm_shear"]["peak"] for x in rows),
    ) for method in METHODS}


def run_panel(name, source, cpu, gpu, rng, repetitions):
    a, b, target, scale, _, _, meta = video(*source, False)
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    x, y, correction, counts = transform(a, b)
    np.testing.assert_array_equal(a.astype(np.float64) @ b.astype(np.float64), target)
    np.testing.assert_array_equal(x.astype(np.float64) @ y.astype(np.float64) + correction, target)
    verification = {"raw": compare(gpu(a, b), cpu(a, b, False)),
                    "prepared": compare(gpu(x, y), cpu(x, y, False))}
    print(name, "CPU parity", verification, flush=True)
    assert all(x["valueMatches"] == x["entries"] for x in verification.values())
    samples = {method: [] for method in METHODS}
    outputs = {}
    for repeat in range(repetitions + 2):
        order = list(METHODS)
        rng.shuffle(order)
        for method in order:
            torch.mps.synchronize()
            start = time.perf_counter_ns()
            out = invoke(method, a, b, gpu)
            torch.mps.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            assert np.isfinite(out).all()
            if repeat >= 2:
                samples[method].append(elapsed)
            outputs[method] = out
    rows = []
    for i, ref in enumerate(target):
        row = dict(index=i, changed=meta["changed"][i], acceptedPairs=counts[i], methods={})
        for method, out in outputs.items():
            error = out[i].astype(np.float64) - ref
            row["methods"][method] = dict(peak=float(abs(error).max()/scale[i]),
                frobenius=float(np.linalg.norm(error)/scale[i]),
                correctlyRoundedFraction=float(np.mean(out[i] == ref.astype(np.float32))),
                nonfiniteEntries=int((~np.isfinite(out[i])).sum()))
        rows.append(row)
    subsets = {"all": rows, "changed": [row for row in rows if row["changed"]]}
    if name == "fresh":
        assert len(subsets["changed"]) == 29
    return dict(fixture=meta, cpuParity=verification, cases=rows, aggregates={
        key: dict(count=len(subset), methods=summary(subset)) for key, subset in subsets.items()},
        batchTimingsMS={k: dict(samples=v, median=statistics.median(v)) for k, v in samples.items()})


def main():
    assert torch.backends.mps.is_available()
    torch.set_grad_enabled(False)
    witness_data = (HERE / "horizon-witness.json").read_bytes()
    witness = json.loads(witness_data)
    cpu, gpu = compile_kernel(witness, 3), Horizon(witness, 36)
    rng = random.Random(20261118)
    runs = 7
    try:
        panels = {name: run_panel(name, source, cpu, gpu, rng, runs) for name, source in FIXTURES.items()}
    finally:
        gpu.close()
    result = dict(metadata=dict(
        device="Apple M4 Max", platform=platform.platform(), torch=torch.__version__,
        numpy=np.__version__, horizon="three-level rank23, six Metal dispatches",
        horizonWitnessSHA256=digest(witness_data), termsSubsetSHA256=digest((R / "horizon-base-terms.json").read_bytes()),
        sourceSHA256={name: digest((HERE / f"video_gpu_horizon.{name}").read_bytes())
                      for name in ("py", "mm", "metal", "dylib")},
        reference="shared exact product checked in binary64 before and after shear",
        precision="FP32 linear order for Horizon and MPS batched FP32 matmul",
        normalization="max(abs(A))*max(abs(B)) per case",
        timing="packed host FP32 inputs to host FP32 output, 36-case batch; shared input and returned output copied for Metal, torch CPU-MPS transfers for GEMM; fresh CPU neighbor_pairs and prepare plus wide restoration in sheared methods; reusable GPU pipelines and scratch; MPS synchronized before and after each invocation",
        warmups=2, repetitions=runs, schedule="shuffled interleaved order, seed 20261118"),
        panels=panels)
    (HERE / "video_gpu_horizon.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with np.errstate(all="ignore"):
        main()
