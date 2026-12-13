# Checking the 6,399-vertex disk witness

The coordinates lie strictly inside radius 1.119691, hence also inside 1.12.
The result is an upper bound on the number of vertices needed at that radius.
It leaves the chromatic number of the whole plane open.

Run these commands from the extracted directory with Python 3 and drat-trim on PATH.

```sh
shasum -a 256 -c SHA256SUMS
python3 -I verify.py --colouring g6399_r112_5colouring.txt --cnf rebuilt.cnf -- g6399_r112.txt 437715884/1000000000 -338925574/1000000000 1119691/1000000
cmp certified.cnf rebuilt.cnf
drat-trim rebuilt.cnf replay.drat
```

Check for `ALL CHECKS PASSED` from the exact geometry and colouring verifier,
byte-for-byte agreement from cmp, and `s VERIFIED` from drat-trim.
The fixed triangle only names three distinct colours. Relabelling colours
always allows this. Every proper four-colouring would satisfy the formula.

An independent geometry checker is in anc/verify.py in the
[Shukla source archive](https://arxiv.org/src/2611.06269).
The DRAT checker is available at [drat-trim](https://github.com/marijnheule/drat-trim).
