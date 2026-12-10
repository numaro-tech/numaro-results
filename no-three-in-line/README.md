# 197,439 dots with no three in a line

On a 131,074 × 131,074 grid this board gains 399 dots over our previous construction and 789 over Kamenetsky’s published example. Exactly 1,110 moves are listed. Any subset can be made at once, giving at least 2¹¹¹⁰ distinct coordinate sets of the same size. This is a finite lower bound. Worldwide priority is unverified. [Construction and proof](secant-exchange/RESULTS.md) · [Kamenetsky’s comparison table](https://arxiv.org/html/2612.02903v1#A1.SS3)

## Verify the board and the entire family

From this folder, run the following command on macOS or Linux with Python 3, a C++17 compiler, curl and unzip.

```sh
./replay.sh
```

The script fetches Kamenetsky’s verifier at a pinned revision, checks the archive digest, reconstructs the board from its compact coordinates, and compares the output with the archived receipt. The expected count is 197,439 points with 272,069,564 exact directions checked. [Compact coordinates](secant-exchange/combined-131074.txt) · [Verifier receipt](secant-exchange/combined-131074.check)

It then regenerates the move list and checks it against the published CSV. An independent C++ checker visits each destination and groups possible endpoints of the other dots by exact, undirected slope. If endpoints belonging to two different dots shared a line through that destination, both dots could be placed there to make a triple. The check passes for all 1,110 destinations. [Move list](secant-exchange/independent-moves.csv) · [Move selection](secant-exchange/neutral.py) · [Family checker](check_family.cpp)

## Rerun the exchange search

The starting board has 197,040 points. The released search inputs describe 7,992 candidate sites and the straight lines that constrain their joint selection. From this folder, run the optimizer with Python and OR-Tools. The command below uses uv to provide the version tested for this release.

```sh
uv run --no-project --with ortools==9.15.6755 python secant-exchange/optimize.py \
  level-search/verified-131074.txt level-search/verified-131074.txt \
  secant-exchange/combined-catalog.txt secant-exchange/combined-lines.txt \
  replayed-board.txt --workers 6 --seconds 120
```

The two starting arguments give the board and the initial feasible solution. The archived run reached `OPTIMAL 399.0 399.0` on this shortlist. Runtime and the choice among equally large boards can vary. The published move list belongs to the exact board in `combined-131074.txt`. [Search code](secant-exchange/optimize.py) · [Solver log](secant-exchange/combined.log) · [Earlier board and search](level-search/RESULTS.md)
