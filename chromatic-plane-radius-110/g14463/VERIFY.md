# A five-chromatic graph inside the open disk of radius 1.10

There are **14,463 points** and **84,539 edges**. All points have distance strictly below **1.099287963** from the origin. This gives an upper bound on the number of vertices needed. The witness does not settle the minimum count, the question below radius 1 or the chromatic number of the whole plane.

[Shukla's paper](https://arxiv.org/abs/2611.06269) and [Parts's account in Polymath16](https://dustingmixon.wordpress.com/2021/02/01/polymath16-seventeenth-thread-declaring-victory/) report a 31,171-point example at radius 1. It also fits radius 1.10. Compared at 1.10, the reduction is 16,708 vertices (53.60%). The previous example fits a smaller disk. The comparison uses sources checked on 13 December 2026.

## Verify the result

The local archive `g14463_r110_verified.zip` contains the graph, colouring, independent checker, canonical formula, proof, certificate and hashes. Extract into a fresh directory. With Python 3, NumPy and [drat-trim](https://github.com/marijnheule/drat-trim) on PATH, run

```sh
shasum -a 256 -c SHA256SUMS
python3 -I verify.py --drat-trim drat-trim
```

The checker rebuilds the formula from all 104,581,953 pairs, checks hashes against certificate.json and invokes the proof checker. Expect `s VERIFIED`. The checked proof used 46,130,453 resolution steps. Running only `python3 -I verify.py` checks the geometry, swap, colouring and formula hash. The full proof needs the binary file in the local archive.

An optional second check requires SciPy and the unmodified ancillary verify.py from [arXiv 2611.06269](https://arxiv.org/src/2611.06269).

```sh
python3 -I verify.py --shukla /path/to/anc/verify.py
```

This second check bounds coordinates on a fixed grid, filters all pair distances by a rigorous error bound and confirms unit distances by three norm evaluations in the common subfield. It uses Shukla's original arithmetic routines. The original command-line file format expects √5 and denominator 96. This witness uses √7 and denominator 4608, so it remains separate from the legacy file-format results.

## Construction and argument

Use the 8/9 construction described by Parts. A 37,423-point half forced its terminals to have equal colours in any four-colouring. Extracting the positive vertex clauses in checked proofs, retaining the terminals and symmetry triangle, reduced the half in stages to 10,864, 8,521 and 7,232 points. The final graph has a separate checked proof. Take two copies of the 7,232-point half, sharing the origin. Rotate the second by cosine 47/128 and sine 45√7/128. The two tips have squared separation 2(8/9)²(1−47/128) = 1. The supplied colouring uses four colours on one copy and adds a fifth at one tip.

Each row of graph.txt consists of the eight coefficients of x followed by the eight coefficients of y. Both denominators are 4608. The basis in order is 1, √3, √7, √21, √11, √33, √77, √231. Every unit edge is included. The verifier checks containment by integer square-root enclosures and identifies edges by all eight coefficients of the squared distance.

Use zero-based indices. Vertex 0 is the hinge and vertices 1 and 7232 are adjacent tips. The verifier checks that exchanging corresponding vertices of the two copies fixes 0 and preserves all edges. At least one tip must differ from the hinge. Exchanging copies if necessary puts such a tip first. Permuting colours then fixes the triangle (0, 2, 9) to (0, 1, 2). Thus the extra clause forbidding both 0 and 1 from having colour 0 is sound. Every four-colouring would satisfy this formula after the two symmetries.

Every vertex must have at least one colour and adjacent vertices must have disjoint colour sets. Choosing a single colour per vertex preserves these conditions. The checked refutation excludes all four-colourings, while five.txt establishes the upper bound. The verifier imports no construction code.
