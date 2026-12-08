"""Plot the two covers in affine coordinates, using the first independent centers as a basis."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

data_dir = Path(__file__).parent / "campaign-20261208"


def affine_coordinates(words):
    origin = words[0]
    points = {origin: ()}
    for word in words[1:]:
        if word in points:
            continue
        direction = tuple((w - v) % 3 for w, v in zip(word, origin))
        points = {
            tuple((v + t * d) % 3 for v, d in zip(point, direction)): coords + (t,)
            for point, coords in points.items()
            for t in range(3)
        }
    assert len(points) == 81 and all(word in points for word in words)
    return {points[word] for word in words}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), dpi=160, facecolor="#080909")
fig.subplots_adjust(left=.035, right=.965, bottom=.04, top=.88, wspace=.12)
for ax, case, label in zip(axes, (3, 15), ("A", "B")):
    words = [tuple(map(int, row)) for row in (data_dir / f"rank-four-cover-{case}.txt").read_text().split()]
    selected = affine_coordinates(words)
    assert len(selected) == 12
    for a, b in product(range(3), repeat=2):
        x, y = 3.8 * a, 3.8 * b
        ax.add_patch(FancyBboxPatch((x-.62, y-.62), 3.24, 3.24, boxstyle="round,pad=0.03,rounding_size=0.17",
                                    facecolor="#111414", edgecolor="#404743", linewidth=.85))
        for c, d in product(range(3), repeat=2):
            used = (a, b, c, d) in selected
            ax.scatter(x+c, y+d, s=90 if used else 21, c="#f1f3eb" if used else "#616963",
                       linewidths=0, zorder=2)
    ax.set(xlim=(-1, 10.6), ylim=(10.6, -1), aspect="equal")
    ax.set_axis_off()
    ax.set_title(f"Construction {label}", fontfamily="DejaVu Sans Mono", fontsize=13, color="#e1e4dc")
fig.savefig(args.output, facecolor=fig.get_facecolor())
