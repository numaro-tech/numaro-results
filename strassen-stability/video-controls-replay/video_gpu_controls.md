# Metal controls for OpenCV video covariance changes

On the Apple M4 Max, PyTorch MPS evaluates the two frozen 36-pair OpenCV fixtures as batches of 27×27 products. Each method starts from the same host FP32 inputs and returns host FP32 output. The CPU FP64 reference evaluates the same product; the fixed-point input construction makes it exact on these cases. Errors use the existing study's max(|A|) max(|B|) normalization. The primary accuracy subset is the 29 fresh pairs whose target is nonzero; timing includes all 36. No video decoding is included.

| Fresh changed: method | Mean normalized peak error | Lower / higher vs direct | Mean correctly rounded entries | 36-case median ms |
|---|---:|---:|---:|---:|
| CPU FP64 BLAS, native FP64 output | 0 | 29 / 0 | 100% | 0.0349 |
| CPU FP64 BLAS, rounded FP32 output | 1.198e-8 | 29 / 0 | 100% | 0.0427 |
| Direct GPU FP32 GEMM | 4.385e-7 | — | 5.61% | 1.377 |
| Centered temporal midpoint | 3.264e-8 | 29 / 0 | 49.30% | 0.927 |
| GPU FP32 Kahan | 1.253e-7 | 29 / 0 | 13.89% | 2.693 |
| Known-pair identity GEMM | 5.627e-8 | 29 / 0 | 43.18% | 1.560 |
| Blind neighbor detector + shear GEMM | 1.088e-7 | 27 / 1 | 33.77% | 85.203 |

The midpoint computes D = X−Y, M = (X+Y)/2, then D Mᵀ + M Dᵀ. Both midpoint and known-pair use the known temporal correspondence, which the blind detector does not receive. Kahan compensates the FP32 summation of FP32 products. The blind method uses the existing CPU `neighbor_pairs` detector followed by shear-only preparation and a GPU GEMM; unlike the earlier CPU full-preparation study, it does not use scaling or an FP64 peeled correction. Every prepared product was checked against the exact FP64 target. The detector and preparation, transfers in both directions, GPU execution and output restoration are included in every relevant timing. Detection is CPU resident, and these are not GPU-detector timings.

The original 28 changed cases have mean normalized peak errors of 4.292e-7, 3.486e-8, 1.209e-7, 5.634e-8 and 1.153e-7 in table order. Its 36-case batch medians are 1.458, 1.123, 2.750, 1.438 and 81.214 ms. The 36-pair batch is the timing unit, not one pair. Each panel and method received two warmups, followed by seven shuffled interleaved measurements synchronized around the complete call. These small-shape adapter timings are not a production-kernel benchmark. Results characterize these fixtures and hardware; they do not establish a universal accuracy or speed ranking.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python video_gpu_controls.py`. The JSON contains per-case accuracy, frame metadata, accepted pair counts, all seven timing samples and aggregate summaries for both panels. Frozen-pixel digests are checked by the reused fixture loader.

The CPU FP64 BLAS controls were measured in a separate run, with two warmups and seven shuffled interleaved samples between the two CPU output precisions. They include conversion from the same host FP32 inputs to FP64, the batched matrix product, and, for the FP32 row, final conversion to FP32. For the original 28 changed pairs the native FP64 mean peak error was zero and the rounded FP32 mean was 1.134e-8; original 36-case median times were 0.0359 and 0.0432 ms. Correct rounding was 100% for both fixtures. Timing across the CPU and GPU runs was not interleaved. The native FP64 row has a different output precision and serves as a separate accuracy control; use the rounded FP32 row for a common-output comparison.

With `PYTORCH_ENABLE_MPS_FALLBACK=0`, creating an MPS FP64 tensor failed: PyTorch reports that MPS does not support float64. This probe does not claim that every possible custom Metal implementation is incapable of software-emulated FP64. The separate CPU timings, per-case scores and probe are in `video_gpu_controls_fp64.json`.

A subsequent run evaluated a blind detector whose sampled neighbor selection, full-pair scores, greedy matching, shear preparation and GEMM all execute on MPS. It received no temporal-pair labels. The detector uses FP32 scores instead of the CPU detector's FP64 scores; it relies on the fixture's 21-bit fixed-point input to make its FP32 pair differences exact and is not a general-input exactness guard. The selected unordered pairs agreed with the CPU matcher on all 36 cases in each fixture. On the 29 fresh changed cases its mean peak was 1.088e-7, lower than direct in 27, higher in one and tied in one. Original changed mean was 1.153e-7, lower in 27 of 28 and higher in one. These agree with the CPU-detector shear results on these inputs, not a proof of parity for other data.

In a separate, warmed and shuffled seven-repeat interleaved run of just direct GEMM and the GPU detector, 36-case medians were 0.437 and 5.943 ms for fresh, and 0.473 and 6.140 ms for original. Both start and finish on the host; the detector timing also includes copying matched pair indices back for diagnostics. The different direct-GEMM timings across runs illustrate why the comparisons within each run are preferable. Script and per-case parity, accuracy and timing data: `video_gpu_controls_detector.py` and `video_gpu_controls_detector.json`.
