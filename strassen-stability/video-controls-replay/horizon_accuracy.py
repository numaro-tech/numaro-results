"""Extract of the independent archived CPU linear evaluator."""
from pathlib import Path
import numpy as np
from accuracy import inputs, linear, plan, serial, tables
from exact_schedule import R, exact_scheme

HERE = Path(__file__).resolve().parent

def compile_kernel(record, depth):
    data = (R / "horizon-base-terms.json").read_bytes()
    schemes = [serial(exact_scheme(spec, data)) for spec in record["schemes"]]
    nodes = []
    for node in record["nodes"]:
        key = schemes[node["scheme"]]
        edges = [
            (id, np.argsort(p), np.argsort(q), np.array(p), np.array(q))
            for id, p, q in node.get("children", [])
        ]
        nodes.append((tables(key), plan(key), edges))

    def run(a, b, tree, id=None):
        batch, n, _ = a.shape
        k = n // 3
        if id is None:
            id = record["roots"][str(depth)]
        (u, v, w), (pu, pv, pw), edges = nodes[id]

        def split(x):
            return x.reshape(batch, 3, k, 3, k).transpose(0, 1, 3, 2, 4).reshape(batch, 9, k, k)

        aa = linear(split(a), u, pu, tree)
        bb = linear(split(b), v, pv, tree)
        if k == 1:
            assert not edges
            products = aa * bb
        else:
            products = np.stack([
                run(np.take(aa[:, t], pinv, axis=1),
                    np.take(bb[:, t], qinv, axis=2), tree, child)[:, p[:, None], q[None, :]]
                for t, (child, pinv, qinv, p, q) in enumerate(edges)
            ], axis=1)
        out = linear(products, w, pw, tree)
        return out.reshape(batch, 3, 3, k, k).transpose(0, 1, 3, 2, 4).reshape(batch, n, n)

    return run


def classical(a, b):
    out = np.zeros_like(a)
    for j in range(a.shape[1]):
        out += a[:, :, j, None] * b[:, None, j, :]
    return out


def metrics(values):
    return dict(mean=float(values.mean()), p95=float(np.quantile(values, .95)),
                maximum=float(values.max()))
