# Replay the OpenCV covariance GPU controls

This bundle reproduces three experiments on a pair of 36-case OpenCV fixture panels.

- `video_gpu_controls.py` runs PyTorch MPS direct FP32 GEMM, the temporal midpoint identity, Kahan accumulation, known-pair GEMM, and blind CPU matching plus GPU GEMM.
- `video_gpu_controls_fp64.py` runs CPU FP64 BLAS with native FP64 and rounded FP32 output and probes FP64 tensor support in MPS.
- `video_gpu_horizon.py` compiles and runs the actual archived three-level, rank-23 Horizon kernel, with raw inputs and blind CPU shear. It reruns the independent CPU linear evaluator and checks every GPU result entry on both fixtures.

The 29 changed fresh cases are the primary accuracy subset. The replay times all 36 cases per panel from packed host inputs to returned host outputs. Matching, shear preparation, and restoration remain on the host. The archived results describe a particular device and software stack. Timing varies even across runs on the same machine.

## Run

The full run requires an Apple Silicon Mac with MPS available and the Xcode command-line tools. The archive was measured on macOS 15.6.1 on an Apple M4 Max with NumPy 2.2.6, PyTorch 2.9.1, and Apple clang 17. With `uv` installed:

```sh
uv run --no-project --with numpy==2.2.6 --with torch==2.9.1 sh replay.sh
python3 verify_against_archive.py --strict
```

The second command requires all archived accuracy fields to match within a small tolerance for host norm calculation. The replay itself reports differences and new timing medians. Different Apple GPU or PyTorch versions may use different reduction orders. The original accuracy and timing JSON stays in `archived/`, while new result files are written beside the scripts. Add `--fp64-only` after `replay.sh` to run the CPU FP64 controls and support probe without building Metal.

The optional `video_gpu_controls_detector.py` and `video_gpu_controls_unified.py` run the separate MPS matcher/GEMM experiment and the interleaved CPU/GPU timing experiment. After materializing fixtures, run each with the same NumPy and PyTorch versions shown above. Pass their script stems to `verify_against_archive.py --strict` to verify their archived accuracy fields.

The optional resident-input/output run excludes host transfers and diagnostic pair-index output. It still matches neighbors afresh on the GPU and synchronizes every timed call. Run the unified experiment first to regenerate the reference accuracy record, then run the resident sensitivity with the same environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --no-project --with numpy==2.2.6 --with torch==2.9.1 python video_gpu_controls_unified.py
uv run --no-project --with numpy==2.2.6 --with torch==2.9.1 python video_gpu_controls_resident.py
python3 verify_against_archive.py --strict video_gpu_controls_unified video_gpu_controls_resident
```

## Fixture provenance and extraction

The two text fixtures embed only the extracted patch bytes and the frame, crop and decoder metadata. The pinned source is OpenCV's [vtest.avi at commit 71d3237a](https://github.com/opencv/opencv/blob/71d3237a093b60a27601c20e9ee6c3e52154e8b1/samples/data/vtest.avi). `materialize_fixtures.py` checks the embedded pixel SHA-256 and writes matching input files for the benchmark scripts. The source video's SHA-256 is `45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf`.

| Pixels | SHA-256 |
|---|---|
| Original | `21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6` |
| Fresh | `e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3` |

The original extractors are included. They download the pinned OpenCV source to a temporary directory, check its SHA-256, decode with OpenCV's FFmpeg backend, and save only the patches.

```sh
uv run --no-project --with opencv-python-headless==4.10.0.84 python video_extract.py video-fixture.npz
uv run --no-project --with opencv-python-headless==4.10.0.84 python video_match_extract.py
```

The benchmark loader checks the decoder's output against the pixel digests. Use the embedded fixture materializer if a different decoder build produces different pixels.

## Horizon formula and source provenance

The Horizon witness is a byte-for-byte copy of the original experiment artifact. Its base formulas are from [Heule, Kauers and Seidl’s collection of matrix multiplication schemes](https://www.algebra.uni-linz.ac.at/research/matrix-multiplication/) and the associated [Journal of Symbolic Computation paper](https://www.sciencedirect.com/science/article/pii/S0747717120301139). The six base records used by the witness are preserved as signed coefficient integers in `horizon-base-terms.json` with their source names and original packed-catalogue digest. The exact reconstruction applies the witness's cyclic orientations, diagonal scales, transpositions and row and column relabelings. Every one of its 15 transformed coefficient triples was checked against reconstruction from the original complete archive.

The original GPU controls and Horizon source come from the accompanying matrix-multiplication research. This bundle extracts the required CPU routines and replaces the full catalogue lookup with the six included records. It moves the MPS requirement to the GPU control's entry point so the CPU FP64 control can load the same fixtures separately. The archived JSON preserves the pre-packaging source hashes. `MANIFEST.sha256` records the packaged source and result files. Metal kernels are supplied as source and compile locally.

[GPU controls notes](video_gpu_controls.md) · [Horizon notes](video_gpu_horizon.md)
