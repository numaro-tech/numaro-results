# Four affine dimensions are necessary and sufficient for a 12-word ternary cover

8 December 2026. The ambient space consists of all 2,187 length-seven ternary words. A center covers all words differing from it in at most three positions. An affine space of dimension three has the form \(v+au+bw+cz\), with coefficients in the field of three elements, and contains 27 possible centers. The inputs to be covered always range over all 2,187 words.

| Restriction on the centers | Smallest number of centers |
|---|---:|
| All centers must lie in some affine space of dimension at most three | **14, exactly** |
| All centers must lie in some affine space of dimension at most four | **11–12** |
| Unrestricted | **11–12**, the published interval |

A 12-center construction therefore needs at least four affine dimensions, and four suffice. A second result concerns local structure. **If an 11-center covering exists, every affine plane contains at most five of its centers.** The conclusions here are reproducible computational results. Priority in the covering-code literature is unestablished. [Published unrestricted interval](https://leapsinbounds.org/constants/ternary-covering-code-7-3/)

## Why three dimensions require 14 centers

Translate the affine space to contain zero. Write its points as all linear combinations of the three rows of a rank-three generator matrix. Coordinate permutations and multiplying individual coordinates by 2 preserve Hamming distance. Thus each nonzero column only matters up to scale, and column order is immaterial. There are 13 projective directions and the zero column.

There are 77,520 multisets of seven such columns. One has rank zero. There are 91 of rank one. For each of the 13 two-dimensional subspaces, there are 330 multisets supported on its four directions and zero. Exactly 301 span that subspace, after removing one rank-zero and 28 rank-one multisets. This leaves 73,515 rank-three multisets. Changing the generator basis partitions them into **70 types**. The independent audit enumerated all 5,616 projective linear maps and verified that the 70 orbits are pairwise disjoint and exhaust all 73,515 multisets.

For each type with subspace \(F\), find the smallest intersection of a radius-three ball with \(F\). If this intersection has size \(s\) for a ball centered at \(x\), every center in \(F\) covers exactly \(s\) inputs in the translate \(x+F\). This follows by translation and the symmetry of the ball about zero. The translate has 27 inputs. Thus \(13s<27\) rules out 13 centers by counting alone. This settles **61 of the 70 types**.

For each of the other nine types, the audit generated a Boolean variable per possible center and a clause for each distinct set of centers covering an input. An at-most-13 constraint completes the formula. All nine formulas are unsatisfiable, and all nine refutations passed the independent DRAT checker. A 14-word construction in one classified subspace covers every input. Its nearest-distance counts are 14, 186, 865 and 1,122 at distances zero through three. [14-word construction](campaign-20261208/rank-three-cover.txt) · [70 verification receipts](campaign-20261208/rank-three-audit.jsonl) · [Independent audit](verify_rank_three.py)

## What changes in dimension four

Orthogonal complements of the 70 three-dimensional spaces give all four-dimensional types. Inverting and transposing a coordinate permutation and scaling gives another Hamming isometry, so the classification carries over. We found two 12-center coverings in different types. Direct checks of all 2,187 distances verified both. Their affine spans each have 81 points, giving dimension four. Combined with the lower bound above, this establishes the minimum dimension for 12 centers. [Construction A](campaign-20261208/rank-four-cover-3.txt) · [Construction B](campaign-20261208/rank-four-cover-15.txt)

At 11 centers, counting excludes 26 four-dimensional types and checked refutations exclude five more. The other **39 types are undecided** after the bounded solver run. Each row records which outcome occurred. [Four-dimensional search](check_rank_four.py) · [11-center decisions](campaign-20261208/rank-four-screen.jsonl)

## Why an 11-center covering cannot use six words of a plane

The earlier result excluded taking all nine points of a plane. Here the remaining five centers can lie anywhere in the seven-dimensional ambient space. There are 30 plane types under Hamming isometry. In each plane the 84 possible six-point subsets fall into 12 translation classes. We audited these classes by expanding their translates back to all 84 subsets. This gives **360 cases**. [Plane classification](../ternary-subnormal-covering-code/RESULT.md) · [Case and control audit](audit_plane_overlap.py)

For each fixed subset, assign nonnegative integer weights to uncovered inputs. The sum of the weights is the mass still to cover. Measure the greatest mass any one of the 2,187 candidate centers can cover. In 195 cases, five times that maximum falls strictly below the required mass. The verifier checks the weights and computes both quantities with integer arithmetic. Linear programming helped find weights and plays no role in verifying the counting inequality.

For the other 165 cases, the checker exhausts completions. Among \(k\) additions covering the remaining points, at least one must cover at least \(1/k\) of the residual mass. Branch on the highest-ranked member and recurse on lower-ranked candidates. The first step uses integer weights. Subsequent steps use the number of residual points. A candidate can be discarded if even its contribution plus \(k-1\) times the largest contribution falls short. At the root, interchangeable coordinates preserve the fixed centers and the weights. Ranking by orbit before index allows the highest-ranked chosen member to be moved to the last member of its orbit. With two additions left, intersection of the possible-center masks for every remaining point checks the final addition exactly.

All 360 cases excluded a completion. Three positive controls exercised the same executable at a budget of 12. It recovered a complete cover when given seven, eight, or ten centers from a known construction. This proof uses exhaustive integer search for the branching cases. [Integer weights](campaign-20261208/six-duals.jsonl) · [Search receipts](campaign-20261208/six-sym-exact.txt) · [Audit and positive controls](campaign-20261208/six-audit.json) · [Exact checker](check_plane_overlap.cpp)

## Reproduction

Run these commands from this directory. The flat audit needs Python with PySAT and the pinned DRAT checker described in [the earlier proof](../ternary-subnormal-covering-code/RESULT.md). The plane audit uses the standard library and a C++20 compiler. The saved integer weights suffice for verification.

~~~sh
python verify_rank_three.py campaign-20261208/rank-three.jsonl campaign-20261208/rank-three-cover.txt ./drat-trim
python verify.py 7 3 12 campaign-20261208/rank-four-cover-3.txt
python verify.py 7 3 12 campaign-20261208/rank-four-cover-15.txt
c++ -O3 -std=c++20 check_plane_overlap.cpp -o /tmp/frame-plane-check
python plane_cases.py < campaign-20261208/six-duals.jsonl | /tmp/frame-plane-check > /tmp/frame-plane-receipts.txt
python audit_plane_overlap.py campaign-20261208/six-duals.jsonl /tmp/frame-plane-receipts.txt seeds/7-3-12.txt /tmp/frame-plane-check
~~~
