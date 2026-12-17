# Unitary perfect numbers with at most three chains

**[unnir](https://github.com/unnir) · 17 December 2026 · Partial result on [Erdős problem 1052](https://www.erdosproblems.com/1052)**

[Read the six-page note](unitary-chains.pdf) · [Inspect the Lean statements](Chains.lean) · [Download the proof archive](unitary-chains.zip?raw=true) · [TeX source](unitary-chains.tex)

**No unitary perfect number needs exactly three chains.** The only ones that can be covered by at most three are **6, 60, 90 and 87360**. Each needs just one or two. The fifth known example needs four. The question of whether there are finitely many unitary perfect numbers remains open.

## What counts as a chain?

A positive integer $n$ is unitary perfect if its proper divisors $d$ with $\gcd(d,n/d)=1$ sum to $n$. For each odd prime $p$ dividing $n$, take the full power $p^{v_p(n)}$ as one component. In a chain, successive components $x<y$ satisfy $x\mid y+1$. The length of a chain is unrestricted.

For example, $87360=2^6\cdot3\cdot5\cdot7\cdot13$. We can pair 3 with 5 because 3 divides 6, and 7 with 13 because 7 divides 14. Both 3 and 7 have to start a chain, so two chains are necessary.

| $n$ | A minimum cover | Chains |
| ---: | :--- | ---: |
| 6 | 3 | 1 |
| 60 | 3 → 5 | 1 |
| 90 | 5 → 9 | 1 |
| 87360 | 3 → 5 and 7 → 13 | 2 |
| 146361946186458562560000 | 3 → 11 → 109, 7 → 13, 19 → 37 and 79 → 157 → 313 → 625 | 4 |

There is a further restriction. **If the minimum is four**, the exponent of 2 must be even, the exponent of 3 must be one, and at least two of 5, 7 and 13 must occur to exponent one. The four-chain case is still unclassified.

## Why this restriction helps

Every unitary divisor chooses a subset of the full prime powers. The sum over these subsets gives the equation

$$
(2^a+1)\prod_{x\in S}(x+1)=2^{a+1}\prod_{x\in S}x,
$$

where $a=v_2(n)$ and $S$ is the set of odd components. If a whole component divides $x+1$, its prime cannot appear in any other factor on the left. This lets us count the chains exactly by counting components that cannot have a predecessor. Within each chain, $x-1$ at least doubles at every step. The resulting geometric bound limits the next component even when we have no bound on the length of the chain.

The [note](unitary-chains.pdf) gives the counting identity, the finite exclusions and the arithmetic that covers arbitrarily large $a$. The formal proof checks the computations in Lean.

## Verify the result

**Quick check.** With Python 3.11 or later run the [standalone script](small.py) from this folder. It checks the unitary divisors and minimum covers of all five examples, then independently tests the three-chain case for $1\le a\le19$. It should finish with 5,002 prefixes and 107,629 trial rows. This covers only the small exponents.

```sh
python3 -I small.py
```

**Full proof.** Download [the archive](unitary-chains.zip?raw=true) and [the checksums](SHA256SUMS). With Bash, Git, [elan](https://github.com/leanprover/elan) and Python 3.11+ installed, run the following in a fresh directory containing those two files.

```sh
grep '  unitary-chains.zip$' SHA256SUMS | shasum -a 256 -c -
unzip unitary-chains.zip
cd unitary-chains
python3 -I verify_lean.py --plan
bash check.sh --replay
```

The plan verifies hashes and counts 3,018 local Lean modules. The last command fetches dependencies, recompiles the sources and runs `leanchecker` on each module. Allow several hours or longer. The archive pins Lean 4.33.1 and [Mathlib](https://github.com/leanprover-community/mathlib4/tree/0df444a360eaa60ab8c11dca51a86af692955474). For a smaller replay of the four-chain restriction, run `bash check.sh --replay QuartetResult`. The archive README describes the separate arithmetic checks in `cert/`.

[Chains.lean](Chains.lean) and [small.py](small.py) here are copies of `Erdos1052/Chains.lean` and `cert/small.py` in the archive. The Lean file needs the rest of the archive to compile. The [entry point's axiom report](axioms.txt) lists only `propext`, `Classical.choice` and `Quot.sound`. All dependencies were checked locally, with previously verified modules reused across the two results. The Python searches are independent checks and supply no premises to the Lean proof.

## Context and review

The definitions come from [Formal Conjectures](https://github.com/google-deepmind/formal-conjectures/blob/f38734212fbfaf2eb2fdfc0f8cee4e0d889fce30/FormalConjectures/ErdosProblems/1052.lean). Related approaches include [Graham on squarefree odd parts](https://www.mathstat.dal.ca/FQ/Scanned/27-4/graham.pdf), [Maciejewski on component dependencies](https://arxiv.org/abs/2605.20475v2) and [Hargrave on repeated odd prime powers](https://doi.org/10.5281/zenodo.24713536).

AI assistance was used for the search, formalization, independent arithmetic checks and writing. This note awaits external review and makes no priority claim. Reports of earlier results, mathematical corrections and independent replay results are welcome through [GitHub Issues](https://github.com/numaro-tech/numaro-results/issues).
