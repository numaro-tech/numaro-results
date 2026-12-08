# Archived rank-23 Horizon on Apple Metal

The GPU kernel evaluates the archived three-level $27\times27$ Horizon schedule with two input expansion stages, one scalar-product stage, and three output contractions. It flattens the tree into level-specific scheme and permutation tables and uses the witness’s coefficient tables. Metal evaluates each linear combination in the archived CPU order, with fast math disabled. All 104,976 returned FP32 entries matched the CPU linear calculation bitwise across both 36-pair fixtures and both raw and sheared inputs. The exact reference is the same binary64 product checked before and after shear and restoration.

| Fixture subset | Pairs | Raw MPS GEMM | Shear + MPS GEMM | Raw Metal Horizon | Shear + Metal Horizon |
|---|---:|---:|---:|---:|---:|
| Original, all | 36 | 4.056e−7 | 8.967e−8 | 2.568e−6 | 1.437e−6 |
| Original, changed | 28 | 4.292e−7 | 1.153e−7 | 2.490e−6 | 1.514e−6 |
| Fresh, all | 36 | 4.362e−7 | 8.761e−8 | 2.828e−6 | 1.790e−6 |
| Fresh, changed | 29 | 4.385e−7 | 1.088e−7 | 2.780e−6 | 1.848e−6 |

The table gives mean peak error divided by the product of the largest input magnitudes for each case. On the 29 changed fresh pairs, blind shear improved Horizon's peak error in 22 cases, and shear with MPS GEMM had lower peak error than either Horizon variant in all 29.

| 36-case batch | Raw MPS GEMM | Shear + MPS GEMM | Raw Metal Horizon | Shear + Metal Horizon |
|---|---:|---:|---:|---:|
| Original | 0.689 ms | 81.770 ms | 0.512 ms | 81.223 ms |
| Fresh | 1.308 ms | 81.483 ms | 0.535 ms | 81.380 ms |

Timing starts with packed host FP32 arrays and ends with host FP32 output. Sheared methods run fresh CPU matching and preparation on each call, then restore on the CPU after returning the GPU output. Raw and sheared Horizon reuse initialized Metal pipelines, coefficient buffers and scratch space. GEMM uses PyTorch MPS and transfers from host inputs on each call. These medians describe the measured implementations on an M4 Max. Each row uses two warmups and seven interleaved samples per method. The archived JSON contains the raw timing samples, per-case accuracy, and input and source fingerprints. [Results and receipt](video_gpu_horizon.json)

To reproduce on Apple Silicon with Xcode command-line tools and uv:

```sh
clang++ -std=c++17 -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal video_gpu_horizon.mm -o video_gpu_horizon.dylib
uv run --no-project --with torch --with numpy python video_gpu_horizon.py
```
