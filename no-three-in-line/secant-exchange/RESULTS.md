# 197,439 points and 1,110 independent moves

On a 131,074 × 131,074 grid we found **197,439 distinct points with no three collinear**. This gains 399 over our 197,040-point starting board and 789 over Kamenetsky’s published 196,650 on the same grid. The new board exchanges 625 sites from our starting board for 1,024 others. The author’s unmodified verifier checked 272,069,564 exact directions after rebuilding the retained modular frame. This is a finite lower bound. Priority among all constructions is unverified. [Published table](https://arxiv.org/html/2612.02903v1#A1.SS3) · [Compact coordinates](combined-131074.txt) · [Verifier output](combined-131074.check)

## Why the family contains at least 2¹¹¹⁰ boards of the same size

We list 1,110 distinct pairs of old and new coordinates. For each pair independently, keep the old dot or move it to the new site. This gives at least **2^1110 distinct coordinate sets**, all with 197,439 dots. Coordinates are labelled in the original square. Even if rotations and reflections count as identical, each equivalence class accounts for at most eight sets. [List of moves](independent-moves.csv)

The geometry check has three parts. The original board is valid. For every proposed new site, an exact integer-slope scan found exactly one pair of original points collinear with it. Its assigned old dot is one member of that pair, so making the move breaks that triple. Finally we grouped straight lines through pairs of proposed new sites and counted the old points on them. We excluded every pair of moves sharing a line that contains three or more sites in the union of the proposals and the old board. This excludes every triple involving two or three new sites. The old endpoints are distinct, the new endpoints are distinct, and the two sets are disjoint. The argument applies to every subset simultaneously. [One-site checks](neutral-options.txt) · [Cross-site lines](neutral-lines.txt) · [Selection and replay script](neutral.py)

## What changed in the search

The first pool contained 613,139 distinct empty sites. No site could enter alone. On the 2,997 sites shortlisted for a joint exchange, CP-SAT found and bounded the best gain at 18 if the published board was protected, and 90 when original sites could move. Extending the region searched gave a combined shortlist of 7,992 sites. CP-SAT reported an optimum of +399 on this shortlist. The optimum of the full grid remains unknown. [Combined solver log](combined.log) · [Line constraints](combined-lines.txt) · [Previous board and author-verifier replay instructions](../level-search/RESULTS.md#independent-replay)

To reproduce the family selection, run the following command in this directory.

```sh
python3 neutral.py neutral-options.txt neutral-lines.txt independent-moves.csv
```
