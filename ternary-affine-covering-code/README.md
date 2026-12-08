# Four affine dimensions for a 12-word ternary cover

The centers are seven-symbol ternary words. A center covers all inputs at Hamming distance at most three. Restricting the centers to a three-dimensional affine space raises the exact minimum to 14. Two different four-dimensional spaces admit 12-center covers. The unrestricted minimum remains 11 or 12.

[Proof, case counts and reproduction steps](AFFINE-RESULT.md)

## Check the constructions

Run these commands from this folder with Python 3.12.

```sh
python3 verify.py 7 3 14 campaign-20261208/rank-three-cover.txt
python3 verify.py 7 3 12 campaign-20261208/rank-four-cover-3.txt
python3 verify.py 7 3 12 campaign-20261208/rank-four-cover-15.txt
```

Each command computes the distance from every one of the 2,187 inputs to its nearest center.

## Reproduce the exclusions

The [proof](AFFINE-RESULT.md#reproduction) gives the plane audit and rank-three audit commands. The plane audit uses Python and a C++20 compiler. For the SAT checks, install the solver dependencies and compile the pinned independent checker in this folder.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'python-sat==1.9.dev23' numpy
curl -fsSLo drat-trim.c https://raw.githubusercontent.com/marijnheule/drat-trim/2e3b2dc0ecf938addbd779d42877b6ed69d9a985/drat-trim.c
cc -O2 drat-trim.c -o drat-trim
python check_rank_four.py campaign-20261208/rank-three.jsonl ./drat-trim --budget 11
```

The [archived four-dimensional search](campaign-20261208/rank-four-screen.jsonl) records 26 counting exclusions, five checked refutations and 39 undecided cases at its search budget.
