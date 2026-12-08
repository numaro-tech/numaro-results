# Twelve centers are necessary for the repeated-tail construction

8 December 2026

The smallest radius-one **subnormal ternary code of length four has 12 words**. There is also an exact result for the construction it produces. For every integer \(p\ge1\), the smallest radius-\((2p+1)\) covering of \(\{0,1,2\}^{4+3p}\) whose centers have a constant last \(3p\) coordinates has **12 centers**. This includes the case where the same four-symbol prefix occurs with different tails. At length seven the exact minimum is still 12 when one center may have an arbitrary tail.

Lobstein and van Wee proposed finding an 11-word subnormal code of this length as a route to an 11-word covering at length seven. The certificates below close that route. The unrestricted \(K_3(7,3)\) interval is still **11–12**. [Lobstein and van Wee, 1989, Section IV-A](https://pure.tue.nl/ws/files/1995874/353803.pdf#page=74) · [Correction to the construction theorem](https://doi.org/10.1109/18.59955) · [Current unrestricted bounds](https://leapsinbounds.org/constants/ternary-covering-code-7-3/)

## A construction attaining 12

Partition these twelve distinct four-symbol words into three classes.

| Class | Prefixes |
|---|---|
| 0 | `0021`, `0102`, `1201`, `2000` |
| 1 | `0210`, `0212`, `1012`, `1120`, `2111` |
| 2 | `0000`, `1111`, `2222` |

For each of the 81 inputs, sum its distance to its nearest word in each class. The maximum sum is 5, which is the subnormal condition for radius one. The prefix code itself has radius one. To make longer centers, append \(3p\) copies of the class label to each prefix. [Explicit witness](campaign-20261208/subnormal-diagonal-12.txt) · [Independent witness checker](verify_subnormal.py)

An empty class cannot give a smaller subnormal code. With the convention that distance to the empty class is four, the two other distances must sum to at most one everywhere. Every prefix would then have to be a codeword.

## Why 11 is impossible in this family

At length seven, let \(d_a(x)\) be the nearest distance from the input prefix \(x\) to a prefix in class \(a\). Let \(k_a\) be the multiplicity of symbol \(a\) in the three-symbol input suffix. The input is covered exactly when some \(d_a(x)\le k_a\). The ten possible suffix multiplicities generate every coverage condition.

An empty class would require all 81 prefixes to occur in other classes to cover inputs whose suffix is three copies of its label. For a class with just one prefix, 16 inputs differ from that prefix at all four positions. Each would have to be a prefix elsewhere. Hence a cover of 11 centers has at least two centers in each class. It is enough to check exactly 11 because a smaller cover could be padded to size 11 within the 243 available centers.

Up to label permutations the class sizes are \((7,2,2),(6,3,2),(5,4,2),(5,3,3),(4,4,3)\). Fix the smallest class. A two-word class has four possible distances. For a three-word class, each of the four prefix positions is either all equal, all distinct, or has one of the three rows as the sole differing row. Count these column types and sort the three singleton counts under row permutations. This gives 20 representatives. A separate enumerator checked the type signatures of all \(\binom{81}{2}\) pairs and \(\binom{81}{3}\) triples against the representatives.

The other two classes are Boolean selections of the required sizes. For each input prefix and suffix multiplicity, if the fixed class fails to cover it, a clause requires that one of the permitted centers in the other two classes cover it. If one clause contains another, the smaller clause suffices. For the fixed class \(\{0000,1111,2222\}\), simultaneous symbol permutations and coordinate permutations allow one selected prefix of class 0 to be chosen from \(\{0000,0001,0011,0012\}\).

**All 52 cases produced a DRAT refutation and passed the independent checker.** A separate native enumeration checked the diagonal \((4,4,3)\) case by visiting 13,014 orbits covering all 1,663,740 possible quartets in one remaining class. Increasing its other class budget to five produced a covering witness that passed a full check. [CNF generator](tail_fixed_class.py) · [Certificate runner](verify_tail_cases.py) · [52 verified receipts](campaign-20261208/checked-tail-certificates.jsonl) · [Native diagonal check](diagonal_tail.cpp)

## Why the same optimum holds for longer tails

For a suffix of length \(3p\), the distance to the constant-\(a\) tail is \(3p-k_a\). Coverage fails precisely when \(k_a\le d_a(x)+p-2\) for every \(a\). For \(p\ge2\) these three upper bounds are nonnegative, so they can accommodate suffix counts summing to \(3p\) exactly when \(\sum_a d_a(x)\ge6\). A missing class fails on its own constant suffix because every other tail already contributes \(3p>2p+1\) mismatches.

Thus a cover of this form at \(p\ge2\) must satisfy the same distance-sum bound of 5 everywhere. It would also cover length seven by the same labeled prefixes. The 52-case lower bound at \(p=1\) therefore applies at every \(p\ge1\). The explicit subnormal code attains 12 throughout.

## One exceptional tail

With one nonconstant tail and ten constant tails, translate the four-symbol exceptional prefix to zero. A permutation of suffix coordinates and a common permutation of their symbols let us assume the tail is either `001` or `012`. The inputs not covered by the exception still need a constant-tail center. For each fixed input prefix and suffix multiplicity, the exception covers the whole group exactly when even the farthest permutation of the suffix is within distance three. Otherwise the ten constant-tail centers must cover that group.

The `222` class is nonempty. If absent, the other ten repeated-tail centers could cover only their own prefixes for an input tail of `222`. The exception covers at most nine additional prefixes on this slice. Among the 81 prefixes this leaves an uncovered input. A permutation of prefix coordinates and independent interchanges of symbols 1 and 2 allow one class-`222` prefix to take the form of a run of ones followed by zeroes. This preserves the exceptional prefix. Both normalized cases produced checked DRAT refutations. A direct scan of all 2,187 inputs recovered precisely the same coverage clauses. The explicit witness still gives an upper bound of 12. [Encoding](one_irregular.py) · [001 receipt](campaign-20261208/irregular-001-certificate.json) · [012 receipt](campaign-20261208/irregular-012-certificate.json) · [Direct check](campaign-20261208/irregular-direct-audit.json)

## A separate search over affine subspaces

An 11-center radius-three cover cannot contain a full two-dimensional affine subspace over \(\mathbb F_3\). Translate the subspace to the origin and use a two-row generator matrix. Coordinate permutations and nonzero coordinate scalings preserve distances. Each column type is either zero or one of four projective lines. The basis-change group acts as all permutations of the four lines. Indeed its projective action is faithful and has order 24. Sorting the four nonzero multiplicities gives 30 rank-two types.

For each type, enumerate every two-center completion. Translations by the nine-word subspace act on first-center choices, so one representative per coset suffices. The exact best case still leaves **24 uncovered**. A separate direct Hamming-distance array also confirmed that every type has no two-center completion. [Search](affine_core.py) · [Exact residual counts](campaign-20261208/affine-core-scores.jsonl) · [Independent check](campaign-20261208/affine-independent.json)

## Reproduce

Use Python 3.12 with PySAT 1.9.dev23 for the proof runner. The witness checks use the Python standard library. The checker used here was `drat-trim` at revision `2e3b2dc0ecf938addbd779d42877b6ed69d9a985`. Its C source SHA-256 is `d834b649f437e091597f5347f259b9f681087f89ca0844d0cee250a1a1a0c2ee`. [Pinned checker source](https://github.com/marijnheule/drat-trim/blob/2e3b2dc0ecf938addbd779d42877b6ed69d9a985/drat-trim.c)

~~~sh
python3 verify_subnormal.py campaign-20261208/subnormal-diagonal-12.txt
python3 verify.py 7 3 12 campaign-20261208/subnormal-diagonal-12.txt
python3 verify_tail_cases.py /path/to/drat-trim --workers 4
python3 one_irregular.py 001 /tmp/unused-witness.txt --conflicts 3000000 --checker /path/to/drat-trim
python3 one_irregular.py 012 /tmp/unused-witness.txt --conflicts 3000000 --checker /path/to/drat-trim
python3 affine_core.py /tmp/affine-near-cover.txt --score
~~~

The unrestricted search found 11-center sets leaving six inputs uncovered. All four saved annealing runs returned to Raval’s published eight-word core under Hamming isometry. Each of two further runs forbidding any seven-center set with all pair distances in `{3, 6}` stopped at 22 uncovered. This latter search restriction covers a wider family than the published forbidden cores. These runs give no global exclusion. [Core comparison](campaign-20261208/core-comparison.json) · [Restricted search, run 1](campaign-20261208/avoid-97.log) · [Restricted search, run 2](campaign-20261208/avoid-131.log) · [Raval’s six-hole analysis](https://doi.org/10.5281/zenodo.22647770)
