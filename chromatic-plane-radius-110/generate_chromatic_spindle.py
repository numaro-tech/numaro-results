"""Plot the disk spindle from graph.txt and five.txt. Floating point is for drawing only."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle
import numpy as np

BG, PAPER, MUTED, GRID = "#050506", "#f3f3ef", "#b5b5b1", "#363638"
COLORS = np.array(["#88d9ff", "#ff947d", "#b9a2ff", "#f7d679", "#71edc6"])
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG,
                     "font.family": "DejaVu Sans Mono", "text.color": PAPER})


def load(folder):
    cert = json.loads((folder / "certificate.json").read_text())
    for name in ("graph.txt", "five.txt"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != cert["sha256"][name]:
            raise ValueError(f"{name} digest differs from the certificate")
    basis = np.sqrt([1, 3, 7, 21, 11, 33, 77, 231])
    xy = np.loadtxt(folder / "graph.txt", dtype=int).reshape(-1, 2, 8) @ basis / cert["denominator"]
    colors = np.loadtxt(folder / "five.txt", dtype=int)
    b = cert["bridge_zero_based"][1]
    if not (len(xy) == cert["vertices"] == 2*b-1 and colors[b] == 4 and sum(colors == 4) == 1):
        raise ValueError("unexpected spindle")
    return xy, colors, b


def canvas(width, height, radius):
    fig = plt.figure(figsize=(width/160, height/160), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1], aspect="equal")
    ax.set(xlim=(-radius*width/height, radius*width/height), ylim=(-radius, radius))
    ax.set_axis_off()
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=160, metadata={"Software": "Numaro / Matplotlib"})
    plt.close(fig)


def thumbnail(points, path):
    fig, ax = canvas(1350, 630, 1.28)
    angle = np.degrees(np.arctan2(*points[2, ::-1]))
    ax.add_patch(Circle((0, 0), 1.10, fill=False, lw=0.85, ec="#77777a"))
    ax.add_patch(Circle((0, 0), 8/9, fill=False, lw=0.66, ec=GRID))
    ax.add_patch(Arc((0, 0), 16/9, 16/9, theta1=0, theta2=angle, lw=0.95, ec=MUTED))
    ax.plot(*points[[1, 0, 2]].T, color=MUTED, lw=1.1)
    ax.plot(*points[1:].T, color=PAPER, lw=2.15)
    ax.scatter(*points.T, s=[52, 72, 96], c=[PAPER, PAPER, COLORS[4]], zorder=5)
    save(fig, path)


def draw(xy, colors, b, mode, path):
    fig, ax = canvas(1320, 1320, 1.16)
    ax.add_patch(Circle((0, 0), 1.10, fill=False, lw=0.8, ec="#79797b"))
    stop = b if mode == "half" else len(xy)
    assignment = colors.copy()
    if mode == "conflict":
        assignment[b] = assignment[1]
    ax.scatter(*xy[:stop].T, c=COLORS[assignment[:stop]], s=2.1 if stop == b else 1.65,
               alpha=0.87, linewidths=0)
    tips = [0, 1] if stop == b else [0, 1, b]
    for i in tips[1:]:
        ax.plot(*xy[[0, i]].T, color=PAPER, lw=1.5, ls=(0, (4, 4)), alpha=.96)
    if stop > b:
        for color, lw in [(BG, 4.2), (PAPER, 1.8)]:
            ax.plot(*xy[[1, b]].T, color=color, lw=lw)
    for i, label in zip(tips, "OAB"):
        ax.scatter(*xy[i], s=205, color=COLORS[assignment[i]], edgecolor=BG, lw=2.2, zorder=4)
        ax.annotate(label, xy[i], xytext=(-21 if i == 0 else 22, 0),
                    textcoords="offset points", ha="center", va="center", fontsize=19,
                    bbox=dict(facecolor=BG, edgecolor="none", pad=1.8))
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    xy, colors, b = load(args.graph_folder)
    thumbnail(xy[[0, 1, b]], args.output / "spindle.png")
    for mode in ("half", "conflict", "five"):
        draw(xy, colors, b, mode, args.output / f"{mode}.png")
