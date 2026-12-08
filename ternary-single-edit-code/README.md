# Thirty-five is optimal for ternary six-symbol messages correcting one edit

**Result.** The largest fixed-length ternary code with six symbols and minimum Levenshtein distance three has exactly **35 codewords**. The exhaustive calculation rules out 36. A verified code of 35 realizes the bound.

The error model permits one insertion, deletion, or substitution in any position. Distinct codewords must have disjoint sets of possible received strings, including transmission without an edit.

## The lower bound

The 35 lines of [code35.txt](code35.txt) are the messages, including their leading zeroes. The 595 pairwise Levenshtein distances have the following distribution.

| Distance | Pairs |
|---:|---:|
| 3 | 277 |
| 4 | 221 |
| 5 | 73 |
| 6 | 24 |

The decoder encounters 152 distinct length-five strings, 455 length-six strings, and 525 length-seven strings. Each of the 1,132 strings decodes to exactly one message. An unchanged word is among the length-six strings.

## The upper bound

In a hypothetical code of 36, the most frequent first symbol occurs 12, 13, 14 or 15 times. Relabel that symbol 0. Enumerate every possible set of words starting with 0, identifying two sets when exchanging symbols 1 and 2 maps one to the other. For each representative, test all ways to complete the code from the words starting with 1 and 2. [METHOD.md](METHOD.md) gives the coverage argument, the five-symbol upper bound, the sound pruning rule and the differences between the checkers.

| Largest first-symbol count | Starting groups checked | Groups with a completion to 36 |
|---:|---:|---:|
| 12 | 22,662,864 | 0 |
| 13 | 410,768 | 0 |
| 14 | 2,814 | 0 |
| 15 | 39 | 0 |
| **Total** | **23,076,485** | **0** |

The evidence directory contains the completed search receipts and positive controls. This is a finite computer-assisted exhaustion. Both programs can be rerun on an ordinary computer. Formalization in a proof assistant and external peer review remain open.

## Reproduce

From this directory, Python 3 alone checks every edit and all pairwise distances in the example.

```sh
python3 verify.py code35.txt
```

For the full decision, choose either native compiler. Each command regenerates the input, checks every pair, verifies the length-five maximum, runs all four cases, and checks that the workers covered every representative. The default is at most four workers. Only the Python standard library is required.

```sh
python3 replay.py --engine cpp --workers 4
python3 replay.py --engine rust --workers 3
```

For a quick partial replay, add `--slices 14 15`. The two largest searches are the cases 12 and 13. The file [METHOD.md](METHOD.md) explains why a partial replay alone cannot settle the full problem.

## Consequences and prior bounds

The same first-symbol partition gives upper bounds of **105** at length seven and **315** at length eight for the same alphabet and error model. The previously listed upper bounds were 108 and 324. [Houghten’s fixed-length ternary table](https://www.cosc.brocku.ca/~shoughten/ternaryedit.html) · [Yeung’s edit-metric tables, updated 16 November 2026](https://abrahamyeung.com/edit-codes/)

SHA-256 of the 35-word file is `ba66826576093bfd82d1f2486440473605bdc05dc9b7f779a8a2e5dba6e78e22`. The generated conflict list has SHA-256 `15ee1dd49f1cadbcf118aa11dc380706d9b4c07d2fcc6c3e67e9a8017f3e73af`.

[Download the reproduction ZIP](https://github.com/numaro-tech/numaro-results/releases/download/artifacts-2026-12-08/reproduction.zip). The full December C++ replay is also available in [the run receipt](evidence/cpp-full-replay-20261208.log).
