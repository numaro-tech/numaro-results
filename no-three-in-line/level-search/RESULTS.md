# 197,040 points on a 131,074 × 131,074 grid

On 10 December 2026 we verified a placement of **197,040 distinct points with no three on a straight line**. It contains every point of Dmitry Kamenetsky’s 196,650-point example on the same board plus **390 more**. Our previous placement held 196,770. This search contributed **270** additional points. The resulting finite lower bound is **D(131074) ≥ 197,040**, or 1.503273 times the side. The optimum and worldwide priority remain open. [Published table](https://arxiv.org/html/2612.02903v1#A1.SS3) · [Published coordinates in compact form](https://raw.githubusercontent.com/dimkadimon/No3InLine/main/studies/larger-grids/data/edits_65537.txt)

## How we found the extra sites

The board has side twice the prime (p=65537). Write (h=(p-1)/2). The common starting frame keeps 196,608 sites from the modular hyperbola (x(y-h)=1 mod p). Kamenetsky added 42 sites to the frame. Our board retains the frame and has 432 additions in total.

We grouped trial positions by their product (k=x(y-h) mod p). This allows one calculation to reject a collision pattern for an entire group. If a candidate with shifted coordinates (u, v) were collinear with two sites on the original hyperbola, at offsets (s,t) along a primitive direction, a necessary discriminant condition is that

$$
(k-1)((s-t)^2 k-(s+t)^2)
$$

be a square or zero modulo (p), provided (s,t,s-t) are nonzero modulo (p). We ranked groups by how many small primitive spacing patterns survive. That ranking only chooses where to search. Every proposed insertion still goes through an integer line check.

For each group we reused a second computation. A point on the frame with modular first coordinate (i u) pairs, on the line through the candidate, with first coordinate (j u), where (j=(i-1)/(ki-1)) when defined. We tested the actual board locations lifting those residues, then screened survivors against the full frame and all previously accepted additions. Each stage kept the preceding board intact. [Search implementation](search.cpp) · [Parallel runner](run.py)

| Group ranks (inclusive) | Central search radius | Additions above frame | Total points |
|---|---:|---:|---:|
| 0–139 | 14,000 | 170 | 196,778 |
| 140–499 | 11,000 | 174 | 196,782 |
| 500–3,199 | 10,500 | 227 | 196,835 |
| 3,200–15,999 | 8,500 | 316 | 196,924 |
| 16,000–43,999 | 7,800 | 414 | 197,022 |
| 44,000–65,534 | 9,800 | 432 | 197,040 |

The passes examine central squares of different radii. They establish the listed lower bound. On a separate side of 1,000,018, the two smaller pilots of this method reproduced the starting count without an additional point. A density above 1.8 on unbounded grid sizes remains a separate open problem. [Epoch challenge](https://epoch.ai/frontiermath/open-problems/no-three-in-line)

## Independent replay

The compact file contains the prime, zero removals, and all 432 added integer coordinates. The published verifier reconstructs the base frame, certifies its line property and then checks exact undirected slopes from each added point to every other point. Duplicate slopes through an added point would exhibit a collinear triple. We also compared the coordinate sets directly, confirming that all 42 published additions are still present. [Compact coordinates](verified-131074.txt) · [Verification output](verified-131074.check) · [Author’s pinned verifier archive](https://raw.githubusercontent.com/dimkadimon/No3InLine/e19b8a1b689eba392c7d26ec3733e88db566dc0e/paper/anc/no3-replay-r2.zip)

From this directory, place the author’s ZIP alongside the compact coordinates, then run

```sh
unzip -p no3-replay-r2.zip studies/improvements/code/verify_frame.cpp > verify_frame.cpp
c++ -O3 -std=c++17 verify_frame.cpp -o verify_frame
./verify_frame verified-131074.txt expanded.csv
```

The optional CSV lists every point. The SHA-256 of the compact coordinate file is `439d9ac0da85c25bb2c35b2ea4f1c5979f978051c375b884e412fbd622e7d4f7`.
