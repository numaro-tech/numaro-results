"""Generate the AES-256 encryption figure from two gate files in the extracted bundle."""
import argparse
from collections import Counter
from itertools import accumulate
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bundle", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.bundle.resolve()))
from circuit import read


def cumulative_ands(path):
    inputs, outputs, gates = read(path)
    depth = dict.fromkeys(inputs, 0)
    counts = Counter()
    for op, out, *wires in gates:
        depth[out] = max(depth[wire] for wire in wires) + (op == "AND")
        if op == "AND":
            counts[depth[out]] += 1
    assert max(depth[out] for out in outputs) == max(counts) == 42
    return list(accumulate((counts[layer] for layer in range(43))))


reference = args.bundle / "upstream/data/slp/aes/aes-encipher/aes256-encipher-a12972-ad42-g70728-gd264-xx57756-1111.circ.txt"
candidate = args.bundle / "full-aes/aes256-encipher-low-ad.slp"
fig, ax = plt.subplots(figsize=(8, 4), dpi=190)
fig.patch.set_facecolor("#080909")
ax.set_facecolor("#080909")
fig.subplots_adjust(left=.095, right=.78, bottom=.22, top=.88)
for path, name, total, color, style in (
    (reference, "Reference", 12972, "#a9afad", "--"),
    (candidate, "Numaro", 9660, "#f5f5ee", "-"),
):
    values = cumulative_ands(path)
    assert values[-1] == total
    ax.step(range(43), values, where="post", linewidth=1.8, color=color, linestyle=style)
    ax.scatter(42, total, s=22, color=color, zorder=3)
    ax.annotate(f"{name}\n{total:,}", (42, total), xytext=(10, 0), textcoords="offset points",
                va="center", color=color, fontsize=11, linespacing=1.15)
ax.set(xlim=(0, 42.5), ylim=(0, 14000), xticks=[0, 7, 14, 21, 28, 35, 42], yticks=[0, 4000, 8000, 12000])
ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
ax.set_xlabel("AND layer", color="#d4d8d2", labelpad=8)
ax.set_title("Cumulative AND gates", loc="left", fontsize=13, color="#efefe9", pad=10)
ax.tick_params(colors="#bcc1bb", length=0, pad=6, labelsize=10)
ax.grid(axis="y", color="#303431", linewidth=.7)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(args.output, facecolor=fig.get_facecolor())
