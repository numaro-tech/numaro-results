"""Compare generic and known-pair shears on pinned real-video covariance changes."""
import hashlib
import json
from pathlib import Path

import numpy as np

from horizon_accuracy import classical, compile_kernel, metrics
from paired_shear import exact_difference, find_pairs, prepare

HERE = Path(__file__).resolve().parent
FRACTION_BITS = 21


def panel(pixels):
    values = pixels.astype(np.int64)
    centered = 13 * values - values.sum(axis=-1, keepdims=True)
    fixed = np.rint(centered * (2**FRACTION_BITS / (13 * 255))).astype(np.int64)
    old, new = fixed[:, 0], fixed[:, 1]
    packed = np.pad(np.concatenate([old, new], axis=2), [(0, 0), (0, 0), (0, 1)])
    packed_t = np.swapaxes(packed, 1, 2).copy()
    packed_t[:, 13:26] *= -1
    target = old @ old.swapaxes(1, 2) - new @ new.swapaxes(1, 2)
    assert np.array_equal(packed @ packed_t, target)
    assert np.max(np.abs(target)) < 2**53
    a, b = [np.ldexp(matrix.astype(np.float32), -FRACTION_BITS)
            for matrix in [packed, packed_t]]
    scale = np.abs(a.astype(float)).max((1, 2)) * np.abs(b.astype(float)).max((1, 2))
    return a, b, np.ldexp(target.astype(np.float64), -2 * FRACTION_BITS), scale


def known_pairs(a, b):
    pairs = []
    for u in range(13):
        v = u + 13
        da = exact_difference(a[:, v], a[:, u])
        db = exact_difference(b[u], -b[v])
        assert da is not None and db is not None
        pairs.append((u, v, da, db))
    return pairs


def known_difference(a, b):
    # Interleave the two terms of each labeled observation's covariance difference.
    old, new = a[:, :, :13], a[:, :, 13:26]
    delta = new - old
    row_delta = b[:, :13] + b[:, 13:26]
    out = np.zeros_like(a)
    for j in range(13):
        out += old[:, :, j, None] * row_delta[:, None, j, :]             + delta[:, :, j, None] * b[:, None, j+13, :]
    return out


def main():
    with np.load(HERE / "video-fixture.npz", allow_pickle=False) as fixture:
        pixels = fixture["pixels"]
        frames = fixture["frames"]
        bounds = fixture["bounds"]
        source_sha256 = str(fixture["source_sha256"])
    assert source_sha256 == "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"
    pixels_sha256 = hashlib.sha256(pixels.tobytes()).hexdigest()
    assert pixels_sha256 == "21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6"
    a, b, target, scale = panel(pixels)
    assert np.all(scale > 0)
    pairs = [find_pairs(x, y) for x, y in zip(a, b)]
    designated = [sum(v == u + 13 and u < 13 for u, v, *_ in items) for items in pairs]
    labeled = [known_pairs(x, y) for x, y in zip(a, b)]
    witness = json.loads((HERE / "horizon-witness.json").read_text())
    horizon = compile_kernel(witness, 3)
    np.testing.assert_array_equal(known_difference(a.astype(float), b.astype(float)), target)
    outputs = {"classical_known_identity": known_difference(a, b)}
    for mode in ["raw", "generic_shear", "generic_full", "labeled_shear"]:
        if mode == "raw":
            x, y, z = a, b, 0
        else:
            pair_lists = labeled if mode == "labeled_shear" else pairs
            transformation = "full" if mode == "generic_full" else "shear"
            x, y, z = map(np.stack, zip(*[prepare(aa, bb, pp, transformation)
                                         for aa, bb, pp in zip(a, b, pair_lists)]))
            np.testing.assert_array_equal(x.astype(float) @ y.astype(float) + z, target)
        outputs[f"horizon_{mode}"] = (horizon(x, y, False).astype(float) + z).astype(np.float32)
        outputs[f"classical_{mode}"] = (classical(x, y).astype(float) + z).astype(np.float32)
    def summarize(selection):
        reference = target[selection]
        denominator = scale[selection]
        summary = {}
        peaks = {}
        for name, out in outputs.items():
            out = out[selection]
            residual = np.abs(out.astype(np.float64) - reference)
            peak = residual.max(axis=(1, 2)) / denominator
            frobenius = np.linalg.norm(residual, axis=(1, 2)) / denominator
            peaks[name] = peak
            summary[name] = dict(peak=metrics(peak), frobenius=metrics(frobenius),
                                 correct_rounding_fraction=float((out == reference.astype(np.float32)).mean()))
        for name, result in summary.items():
            baseline = peaks[name.split("_", 1)[0] + "_raw"]
            result["lower_peak_count_vs_own_raw"] = int(np.count_nonzero(peaks[name] < baseline))
            result["higher_peak_count_vs_own_raw"] = int(np.count_nonzero(peaks[name] > baseline))
        return summary

    identical_features = np.all(a[:, :, :13] == a[:, :, 13:26], axis=1).sum(axis=1)
    changed = (target != 0).any(axis=(1, 2))
    result = dict(source_sha256=source_sha256, pixels_sha256=pixels_sha256,
                  fraction_bits=FRACTION_BITS, cases=len(a), frames=frames.tolist(),
                  patch_positions=bounds.tolist(), found_pair_counts=list(map(len, pairs)),
                  designated_pair_counts=designated, exactly_identical_feature_pairs=identical_features.tolist(),
                  covariance_changed=changed.tolist(), scores=summarize(slice(None)),
                  changed_only_scores=summarize(changed))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
