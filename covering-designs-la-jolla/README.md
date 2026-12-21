# Covering-design records improving the La Jolla Covering Repository

[Numaro report NUMARO-2026-006](https://numaro.tech/research/covering-designs-la-jolla-2026/)

## December 21, 2026

[51 direct designs and four derived bounds](dec2026/) improve the saved comparison table. The audit checks 2,357,439 subsets and compares both tables after propagation. Six synthetic constrained suites have a separate checker.

```sh
python3 dec2026/verify.py
python3 dec2026/matrices/verify_matrix.py
```

## July 3, 2026

The audit enumerates all four-subsets for C(92,7,4). The other three bounds use the induction theorem and assume valid source coverings. See [the package notes](README.txt).

```sh
python3 audit.py
```
