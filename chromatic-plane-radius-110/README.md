# Five colors in a disk of radius 1.10

These three unit-distance graphs give four **upper bounds** on the minimum number of vertices needed to force exactly five colors in an open disk. The results are computationally certified and await external review.

| Radius | Published comparison | Vertices | Unit edges | Reduction | Files |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1.10 | 31,171 | 14,463 | 84,539 | 53.6% | [Graph and checks](g14463/) |
| 1.12 | 31,171 | 6,399 | 33,135 | 79.5% | [Graph and checks](g6399/) |
| 1.15 | 8,168 | 3,930 | 19,875 | 51.9% | [Earlier graph](../chromatic-plane-disks/g3930.txt) |
| 1.25 | 5,713 | 3,930 | 19,875 | 31.2% | [Same graph](../chromatic-plane-disks/g3930.txt) |

Comparisons use [Shukla (2026), Section 1 and Table 1](https://arxiv.org/abs/2611.06269v1), checked on 13 December 2026. Polymath's 31,171 points fit in a closed disk of radius one, which fits strictly inside both larger disks. The improvement at radius 1.10 is 16,708 fewer points. Optimality and the chromatic number of the plane remain open.

## Replay the proofs

Download the ZIP for the graph you want to check. Each contains the stand-alone verifier, graph, five-coloring, four-color formula, binary DRAT proof, logs and hashes. The browsable folders omit the formula and binary proof. Compare the ZIP digest with [SHA256SUMS](SHA256SUMS) and extract each archive into its own empty directory. Install Python 3.10+ and [drat-trim](https://github.com/marijnheule/drat-trim/tree/2e3b2dc0ecf938addbd779d42877b6ed69d9a985) on your PATH. Run the corresponding commands from inside the extracted directory.

**Radius 1.10** · [Download the 14,463-point ZIP](g14463_r110_verified.zip) · [Construction and symmetry argument](g14463/VERIFY.md)

Install NumPy in your Python environment first. The verifier regenerates the formula and checks its digest before running the proof checker.

```sh
shasum -a 256 -c SHA256SUMS
python3 -I verify.py --drat-trim drat-trim
```

[check_tips.py](check_tips.py) reproduces the illustration in the report. From this repository folder, run `python3 check_tips.py /path/to/extracted-directory` after verification. The script first checks every coordinate of the rotation with integer arithmetic. Repeating the four colors from the first half on the second creates just one conflict, between vertices 1 and 7232 (zero-based). The fifth color goes on vertex 7232 alone. Ruling out **every** four-color assignment requires the refutation above.

**Radius 1.12** · [Download the 6,399-point ZIP from GitHub Releases](https://github.com/numaro-tech/numaro-results/releases/download/chromatic-plane-2026-12-13/g6399_r112_verified.zip) · [Verification notes](g6399/VERIFY.md)

Allow about 1.2 GB for the extracted files. This graph improves our earlier 6,557-point example by 158 vertices.

```sh
shasum -a 256 -c SHA256SUMS
python3 -I verify.py --colouring g6399_r112_5colouring.txt --cnf rebuilt.cnf -- g6399_r112.txt 437715884/1000000000 -338925574/1000000000 1119691/1000000
cmp certified.cnf rebuilt.cnf
drat-trim rebuilt.cnf replay.drat
```

Both replays should end with a checker verdict of `s VERIFIED`. The 6,399-point proof reuses a larger proof. The checker ignores deletion requests for 32 absent clauses. The [certificate](g6399/g6399_r112_certificate.json) explains those warnings.

To check the concentric crop discussed in the article, run `python3 g6399/check_clip.py /path/to/rebuilt.cnf` from this repository folder. The script uses the exact center of this example, removes points outside the open disk of radius 1.10 and counts the remaining edges. It reports 6,228 vertices and 31,487 edges. This count alone gives no certificate of the cropped graph’s chromatic number.

**Radii 1.15 and 1.25** · [3,930-point graph, coloring and replay instructions](../chromatic-plane-disks/README.md)

The two coordinate formats differ. The 14,463-point graph uses square roots of 3, 7 and 11 with denominator 4,608. The other graphs use square roots of 3, 5 and 11 with denominator 96. Use the verifier in the matching folder.

## Regenerate the figures

Run `python3 generate_chromatic_spindle.py g14463 plots` with NumPy and Matplotlib installed. The script checks the inputs against the certificate, projects the exact coordinates for display and draws the thumbnail and three stages of the coloring. The dashed segments have length 8/9. The solid segment has length one.
