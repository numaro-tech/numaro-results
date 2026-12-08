# Record-ladder row for constants/3a.md

Proposed updated lower-bound row for the Gyarmati–Hennecart–Ruzsa sum–difference constant C_3a:

| Lower bound | Year | Source | Method |
|---|---|---|---|
| 1.14465 | 2007 | GHR2007 | simplex projection (mixed radix) |
| 1.1479 / 1.1584 | 2025 | AlphaEvolve (GGSWT2025) | explicit integer sets |
| 1.173050 | 2025 | Gerbicz (arXiv:2505.16105) | contiguous base-11 capped digits |
| 1.173077 | 2025 | Zheng (arXiv:2506.01896) | contiguous family m→∞ limit |
| 1.1740744 | 2026 | Griego (PR #71) | sparse base-21 capped digits |
| 1.1835129324 | 2026 | Mosaic Intelligence (PR #95) | sparse base-33 capped digits, finite d=420 |
| **1.187326127925948** | **[FILL IN]** | **[FILL IN]** | **sparse base-89 capped digits, large-deviation limit** |

Upper bound: 4/3 (GHR2007). Digit-lemma ceiling: 5/4 (GHR2007, alphabet-independent).

Certificate: `wins/gsd_3a/` (verify.py + gsd_3a_cert.json). Rigorous interval lower endpoint
1.187326127925948, margin +0.0038131955 over the previous record, strictly below 4/3 and 5/4.
