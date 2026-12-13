# Five colors in a disk of radius 1.12

Each row of a graph file describes a point. Every pair exactly one unit apart must receive different colors. The first graph gives N(28/25) ≤ 6,557. The second gives N(23/20) ≤ 3,930 and consequently N(5/4) ≤ 3,930. These are upper bounds on the minimum number of vertices. Both use the center (7/16, −1693/5000) and the coordinate format from [Chandan Shukla’s paper](https://arxiv.org/abs/2611.06269).

| Graph | Points | Unit edges | Five-color assignment | Certification log excerpt |
| --- | ---: | ---: | --- | --- |
| [Radius 1.12](g6557_r112.txt) | 6,557 | 34,056 | [Colors](g6557_r112_5colouring.txt) | [Checks](g6557_r112.log) |
| [Radius 1.15](g3930.txt) | 3,930 | 19,875 | [Colors](g3930_5colouring.txt) | [Checks](g3930.log) |

## Reproduce the checks

Run these commands from this folder with Python 3.10 or later. The included program uses the standard library. It checks every pair with integer arithmetic, tests strict containment with rational bounds, verifies the supplied coloring and writes a SAT instance for four colors. The edge files use one-based vertex numbers in graph-file order.

```sh
python3 verify.py --colouring g6557_r112_5colouring.txt --edges g6557_r112.edges --cnf g6557_r112.cnf -- g6557_r112.txt 7/16 -1693/5000 28/25
python3 verify.py --colouring g3930_5colouring.txt --edges g3930.edges --cnf g3930.cnf -- g3930.txt 7/16 -1693/5000 23/20
```

A proper five-color assignment proves that five colors suffice. To prove that four fail, install [Kissat](https://github.com/arminbiere/kissat) and [drat-trim](https://github.com/marijnheule/drat-trim) on your PATH, then run the following. Allow several gigabytes of free disk space. The logs record the original runs. The commands regenerate the proof files locally.

```sh
for graph in g6557_r112 g3930
do
  kissat -n "$graph.cnf" "$graph.drat" || test "$?" -eq 20 || exit 1
  drat-trim "$graph.cnf" "$graph.drat" || exit 1
done
```

For each graph, look for Kissat’s UNSATISFIABLE result (exit code 20) and drat-trim’s `s VERIFIED`. Three mutually adjacent vertices receive fixed, different colors in the formula. Renaming colors makes this possible in any valid four-color assignment.

For an independent geometry and coloring check, download the ancillary verify.py from Shukla’s [arXiv submission](https://arxiv.org/abs/2611.06269v1), save it as shukla_verify.py and install NumPy and SciPy.

```sh
python3 shukla_verify.py --colouring g6557_r112_5colouring.txt -- g6557_r112.txt 7/16 -1693/5000 28/25
python3 shukla_verify.py --colouring g3930_5colouring.txt -- g3930.txt 7/16 -1693/5000 23/20
```

## How the two graphs arose

Restricting Shukla’s 8,168 points to the radius-1.12 disk left 7,942 points that could be colored with four colors. We added 9,283 lattice points in the same disk and removed nine vertices with fewer than four neighbors. The remaining graph required five colors. Repeatedly keeping vertices used in proofs that four colors fail reduced the graph through 17,216 → 12,613 → 11,309 → 10,693 → 9,051 → 8,828 → 6,557. Of the final points, 3,899 are in Shukla’s graph and 2,658 came from the lattice search.

For radius 1.15, we reduced the original 8,168 points directly. All 3,930 surviving points also lie strictly inside the concentric disk of radius 1.25.
