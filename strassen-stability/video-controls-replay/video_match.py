"""Compare fixed sign signatures to four nearest sampled neighbors for exact shears."""
import hashlib
import json

import numpy as np

from horizon_accuracy import HERE, classical, compile_kernel, metrics
from paired_shear import exact_difference, find_pairs, panel_data, prepare
from video_accuracy import known_difference, panel


def candidate_edges(a, b, neighbors=4):
    n = len(a)
    positions = np.linspace(0, n - 1, min(n, 8), dtype=int)
    left = a[positions].T.astype(np.float64)
    right = b[:, positions].astype(np.float64)
    an = np.abs(left).max(axis=1)
    bn = np.abs(right).max(axis=1)
    old = an * bn
    old = old[:, None] + old[None, :]
    scores = np.full((n, n), np.inf)
    for sign in [1, -1]:
        da = np.abs(left[None, :, :] - sign * left[:, None, :]).max(axis=2)
        db = np.abs(right[:, None, :] + sign * right[None, :, :]).max(axis=2)
        new = an[:, None] * db + da * bn[None, :]
        ratio = np.divide(new, old, out=np.full_like(new, np.inf), where=old != 0)
        scores = np.minimum(scores, ratio)
    scores = np.minimum(scores, scores.T)
    np.fill_diagonal(scores, np.inf)
    pairs = set()
    for u in range(n):
        row = scores[u].copy()
        for _ in range(min(neighbors, n - 1)):
            v = int(row.argmin())
            if not np.isfinite(row[v]):
                break
            row[v] = np.inf
            pairs.add((min(u, v), max(u, v)))
    return sorted(pairs)


def neighbor_pairs(a, b):
    candidates = candidate_edges(a, b)
    an = np.abs(a).max(axis=0).astype(np.float64)
    bn = np.abs(b).max(axis=1).astype(np.float64)
    improving = []
    tested = 0
    for u, v in candidates:
        old = an[u] * bn[u] + an[v] * bn[v]
        if old == 0:
            continue
        for sign in [1, -1]:
            # Reversing the direction only gives sign changes in these same differences.
            da = exact_difference(a[:, v], sign * a[:, u])
            db = exact_difference(b[u], -sign * b[v])
            tested += 1
            if da is None or db is None:
                continue
            am, bm = float(np.abs(da).max()), float(np.abs(db).max())
            forward = an[u] * bm + am * bn[v]
            backward = an[v] * bm + am * bn[u]
            if min(forward, backward) * 4 > old:
                continue
            if forward <= backward:
                improving.append((forward / old, u, v, da, db))
            else:
                improving.append((backward / old, v, u, -sign * da, sign * db))
    # Bucketing or selection could remove the log n overhead. The full checks dominate at n=27.
    improving.sort(key=lambda item: item[:3])
    claimed, pairs = set(), []
    for _, u, v, da, db in improving:
        if u not in claimed and v not in claimed:
            pairs.append((u, v, da, db))
            claimed.update([u, v])
    return pairs, (len(candidates), tested)


def video(filename, digest, changed_only):
    with np.load(HERE / filename, allow_pickle=False) as fixture:
        pixels = fixture["pixels"]
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == digest
        assert str(fixture["source_sha256"]) == "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"
        frames, positions = fixture["frames"], fixture["bounds"]
    a, b, target, scale = panel(pixels)
    changed = (target != 0).any(axis=(1, 2))
    select = changed if changed_only else np.ones(len(a), dtype=bool)
    a, b, target, scale = (arr[select] for arr in (a, b, target, scale))
    labels = [{(i, i+13) for i in range(13)} for _ in a]
    control = known_difference(a, b)
    return a, b, target, scale, labels, control, dict(frames=frames[select].tolist(),
        positions=positions[select].tolist(), changed=changed[select].tolist(), pixel_sha256=digest)


def hidden():
    aa, bb, tt, ss, labels, controls = [], [], [], [], [], []
    seeds = [55201, 55213, 55217]
    for seed in seeds:
        a, b, target, den = panel_data(27, 32, seed, "hidden")
        rng = np.random.default_rng(seed + 597)
        for x, y in zip(a, b):
            permutation = np.argsort(rng.permutation(27))
            signs = rng.choice([-1, 1], size=27)
            ordered = permutation.reshape(-1)
            labels.append({tuple(sorted([u, v])) for u, v in zip(ordered[:26:2], ordered[1:26:2])})
            out = np.zeros((27, 27), dtype=np.float32)
            for u, v in zip(ordered[:26:2], ordered[1:26:2]):
                sign = signs[u] * signs[v]
                da = exact_difference(x[:, v], sign * x[:, u])
                db = exact_difference(y[u], -sign * y[v])
                assert da is not None and db is not None
                out += x[:, u, None] * db[None, :] + da[:, None] * y[None, v]
            u = ordered[-1]
            out += x[:, u, None] * y[None, u]
            controls.append(out)
        aa.append(a)
        bb.append(b)
        tt.append(target)
        ss.append(den)
    return *[np.concatenate(group) for group in (aa, bb, tt, ss)], labels, np.stack(controls), dict(seeds=seeds)


def evaluate(a, b, target, scale, labels, control, metadata, horizon):
    old_pairs = [find_pairs(x, y) for x, y in zip(a, b)]
    new_pairs, work = zip(*(neighbor_pairs(x, y) for x, y in zip(a, b)))
    diagnostics = {}
    variants = {"classical_known_identity": control,
                "classical_raw": classical(a, b), "horizon_raw": horizon(a, b, False)}
    for matcher, pairs in [("signature", old_pairs), ("neighbors", new_pairs)]:
        accepted = [len(p) for p in pairs]
        correct = [sum(tuple(sorted([u, v])) in label for u, v, *_ in p)
                   for p, label in zip(pairs, labels)]
        diagnostics[matcher] = dict(accepted=accepted, designated=correct)
        for mode in ["shear", "full"]:
            x, y, z = map(np.stack, zip(*[prepare(aa, bb, pp, mode)
                                         for aa, bb, pp in zip(a, b, pairs)]))
            np.testing.assert_array_equal(x.astype(np.float64) @ y.astype(np.float64) + z, target)
            variants[f"classical_{matcher}_{mode}"] = (classical(x, y).astype(float) + z).astype(np.float32)
            variants[f"horizon_{matcher}_{mode}"] = (horizon(x, y, False).astype(float) + z).astype(np.float32)
    outcomes = {}
    peaks = {}
    for name, out in variants.items():
        error = np.abs(out.astype(np.float64) - target)
        peak = error.max(axis=(1, 2)) / scale
        peaks[name] = peak
        outcomes[name] = dict(peak=metrics(peak), frobenius=metrics(np.linalg.norm(error, axis=(1, 2)) / scale),
                              correctly_rounded_fraction=float(np.mean(out == target.astype(np.float32))))
    for kernel in ["classical", "horizon"]:
        for mode in ["shear", "full"]:
            new = peaks[f"{kernel}_neighbors_{mode}"]
            old = peaks[f"{kernel}_signature_{mode}"]
            outcomes[f"{kernel}_neighbors_{mode}"].update(
                lower_vs_signature=int((new < old).sum()), higher_vs_signature=int((new > old).sum()))
    return dict(cases=len(a), metadata=metadata, possible_designated_pairs=sum(map(len, labels)),
                matches=diagnostics, sampled_neighbors=[v for v, _ in work],
                full_sign_checks=[v for _, v in work], outcomes=outcomes)


def main():
    witness = json.loads((HERE / "horizon-witness.json").read_text())
    horizon = compile_kernel(witness, 3)
    recipes = {
        "original_video_changed": lambda: video("video-fixture.npz",
            "21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6", True),
        "fresh_video": lambda: video("video_match-fixture.npz", "e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3", False),
        "fresh_video_changed": lambda: video("video_match-fixture.npz",
            "e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3", True),
        "hidden_integer": hidden,
    }
    results = {name: evaluate(*source(), horizon) for name, source in recipes.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
