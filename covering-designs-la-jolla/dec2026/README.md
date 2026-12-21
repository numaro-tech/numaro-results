# December 2026 covering designs

[Download 51 designs and checker](downloads/coverings.zip) · [Download six test suites and checker](downloads/matrices.zip)
[Numaro report](https://numaro.tech/research/covering-designs-la-jolla-2026/#december) · [Results and induction recipes](results.json) · [Saved comparison table](baseline.json)

Run these commands from this directory with Python 3.8 or later. No third-party packages are needed.

```sh
python3 verify.py
python3 matrices/verify_matrix.py
shasum -a 256 -c SHA256SUMS
```

## What the checker proves

Each C_v_k_t_n.txt file has n distinct blocks of k increasing integers from 1 through v. The checker enumerates every t-subset and removes those contained in the supplied blocks. All 48 triple designs and three quadruple designs pass, covering 2,357,439 required subsets with zero missing. A witness proves an upper bound on the minimum.

The checker compares 9,482 entries before and after inserting the 51 direct results. On each table it applies monotonicity in v and k, induction on a point and Pascal recursion until no bound changes. Four additional improvements follow by recursion. They depend on the input bounds and have no separate witness files.

| Cell | Listed | After baseline closure | New upper bound |
|---|---:|---:|---:|
| C(49,12,4) | 723 | 723 | 581 + 139 = 720 |
| C(55,13,4) | 852 | 822 | 666 + 155 = 821 |
| C(59,13,4) | 1,223 | 1,214 | 1,023 + 190 = 1,213 |
| C(63,13,4) | 1,668 | 1,664 | 1,429 + 234 = 1,663 |

## Comparison dates and accounting

The December compilation combines the March [La Jolla snapshot](https://github.com/dmgordo/LJCR) with [Wynand van Staden’s search and derived tables](https://github.com/WynandVStaden/covering-design-records/tree/9919be78ad91009d75e3f4af10c1e3c9117240ee/data). The search status is dated October 25. The verifier takes these input bounds as given. Current rankings, repository acceptance and optimality are outside this audit.

| Blocks saved | Direct | Derived | Total |
|---|---:|---:|---:|
| March La Jolla | 276 | 57 | 333 |
| December compilation | 103 | 49 | 152 |
| December after closure | 92 | 6 | 98 |

For C(69,12,3), monotonicity already gives 337 from C(70,12,3), improving the listed 348. The new witness uses 331. Counting six blocks saved against 337 avoids double-counting the 11 already implied by the baseline.

## Synthetic test matrices

The [six CSV files](matrices/) use one-based levels and no header. The independent checker enumerates all valid rows, rejects forbidden or duplicate rows and compares every feasible pair or triple with the selected suite. A star in an exclusion matches any level.

| Model and factor order | Valid rows | Pairwise | Three-way |
|---|---:|---:|---:|
| Hardware — board, firmware, memory, bus, driver | 72 | 12 | 28 |
| Browser — OS, browser, locale, viewport, session, network | 220 | 15 | 35 |
| Agent — model, tool, language, context, retry, format, memory | 312 | 13 | 32 |

The greedy selector takes the lexicographically first valid row with the most uncovered interactions at each step. These examples compare against exhaustive valid configurations. They do not measure customer outcomes or compare with ACTS.
