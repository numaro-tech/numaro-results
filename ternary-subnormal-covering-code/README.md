# The smallest length-four ternary subnormal code of radius one has 12 words.

Write $d(x,C)$ for the minimum Hamming distance from $x$ to a word in $C$. The following three classes partition a radius-one code in $\{0,1,2\}^4$.

| Class | Words |
|---|---|
| $C_0$ | `0021`, `0102`, `1201`, `2000` |
| $C_1$ | `0210`, `0212`, `1012`, `1120`, `2111` |
| $C_2$ | `0000`, `1111`, `2222` |

Over all 81 inputs, the largest distance to the union is 1 and the largest sum of the three class distances is 5. This verifies the radius and the subnormality condition.

For the converse, append three copies of the class label to each word. Any 11-word subnormal code would yield an 11-center radius-three covering of length seven with constant tails. Up to symmetry, the possible sizes of the three classes give 52 cases. All 52 have independently checked proofs of unsatisfiability. The unrestricted seven-symbol minimum remains between 11 and 12.

[Full argument and sources](RESULT.md) · [Witness](campaign-20261208/subnormal-diagonal-12.txt) · [52 checker receipts](campaign-20261208/checked-tail-certificates.jsonl)

## Reproduce

From this folder, run the witness checks with Python 3.12. The witness stores each four-symbol word followed by three copies of its class label.

```sh
python3 verify_subnormal.py campaign-20261208/subnormal-diagonal-12.txt
python3 verify.py 7 3 12 campaign-20261208/subnormal-diagonal-12.txt
```

To regenerate and check all 52 refutations, install the pinned PySAT package in a virtual environment and compile the independent checker with a C compiler.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'python-sat==1.9.dev23'
curl -fsSLo drat-trim.c https://raw.githubusercontent.com/marijnheule/drat-trim/2e3b2dc0ecf938addbd779d42877b6ed69d9a985/drat-trim.c
cc -O2 drat-trim.c -o drat-trim
python verify_tail_cases.py ./drat-trim --workers 4
```

The runner regenerates each Boolean formula, obtains a DRAT proof, and checks it before printing a receipt with the case number and hashes. The archived receipts record those checks. The best unrestricted [11-center candidate](campaign-20261208/anneal-11.txt) leaves six of the 2,187 inputs uncovered.
