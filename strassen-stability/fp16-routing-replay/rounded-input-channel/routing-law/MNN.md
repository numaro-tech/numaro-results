# A package-level test of rounded Strassen operands

On Apple M4 Max, the public ARM64 MNN 3.6.2 Python wheel reproduces loss of small, exactly representable input values in its low-precision CPU execution of a static 1×1 convolution. The result depends on how weights enter the network. Express with weights as separate inputs produced correct outputs on the initial 12 copy/permutation tests. For the production-style test we built an MNN model with weights embedded in the Convolution2D operator and ran it with the public Interpreter API.

## Reproduction

One sample, one CPU thread, input shape [1,n,1,n], n input and output channels, zero bias, unit stride, no activation. Each input is exactly representable in FP16. Diagonal quadrants of the mathematical input matrix contain ±1, and off-diagonal quadrants contain ±1/4096. We used identity weights, signed channel permutations, and a dense Walsh sign matrix. The copy and permutation references are exact array indexing. The dense reference is an integer Walsh transform of the stored inputs followed by one nearest-even FP16 rounding.

| n | Exact copy or signed permutation, embedded Low, wrong entries per input | Maximum absolute error | Signed permutation, embedded High, wrong entries |
|---:|---:|---:|---:|
| 256 | 0 / 65,536 | 0 | 0 |
| 512 | 65,536 / 262,144 | 1/4096 | 0 |
| 768 | 147,456 / 589,824 | 1/4096 | 0 |
| 1,024 | 262,144 / 1,048,576 | 1/4096 | 0 |

On the released wheel a debugger trace of the 512-channel signed-permutation embedded case reached Convolution1x1Strassen::onExecute once and ARM82StrassenMerge 32 times. A separate multi-input control reached ConvolutionTiledExecutorMultiInput::onExecute. MNN implements a Strassen–Winograd schedule, whose precise input forms differ from those of the standard-Strassen routing theorem. In the MNN source, changing a small A21 can be erased in both A11−A21 and A21+A22; subsequent left forms use those rounded values or raw A11, A12, A22. For dense Walsh weights, flipping one entire small input quadrant produced byte-identical embedded Low outputs on both 512 and 1,024, although the exact correctly rounded references differ. Embedded High gave the exact real output for the original input, and the separate-weight Low control gave the correctly rounded FP16 output for both inputs. These are finite measurements on a stress case. The MNN Low precision setting alone makes no pledge of correct rounding. [Published wheel](https://pypi.org/project/MNN/3.6.2/) · [Convolution factory](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/ConvolutionFloatFactory.cpp) · [Winograd operand formation](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/cpu/compute/StrassenMatmulComputor.cpp) · [ARM82 low-precision primitives](https://github.com/alibaba/MNN/blob/3.6.2/source/backend/arm82/Arm82Functions.cpp) · [Raw embedded trials](mnn-embedded.json)

## A narrow optimization worth discussing with the maintainers

For a static 1×1 weight matrix containing exactly one ±1 per row and column, with zero bias and no activation, the layer simply reorders and possibly negates channels on finite real inputs. We expressed this operation with MNN’s existing Gather and Multiply. For the single-batch test the input is reshaped into channels by spatial positions, gathered along channels, multiplied by broadcast signs and reshaped back. This demonstrates the execution alternative. There is no automatic rewrite in this experiment. A general converter change would need to preserve batch, layout, padding/stride, dtype, quantization and the project's semantics for signed zeros and nonfinite inputs. An actual model containing this pattern would help establish demand. The gather optimization applies only to this special layer.

| Signed permutation, M4 Max | Static convolution | Gather and signs | Wrong after gather |
|---:|---:|---:|---:|
| 256 | 0.0342 ms | 0.0135 ms | 0 |
| 512 | 0.2765 ms | 0.0412 ms | 0 |
| 1,024 | 2.0190 ms | 0.1703 ms | 0 |

Reported values are medians of 12 interleaved, randomized CPU-session executions after three warmups, one thread. Input copies, output reads and model conversion occur outside the timed region for both methods. Results are single-machine microbenchmarks. For dense Walsh weights the separate-weight path traded speed for accuracy; at 1,024 channels it took 2.439 ms against 2.036 ms embedded, with zero versus 195,825 incorrect FP16 roundings. [Signed permutation timings](mnn-gather.json) · [Dense control timings](mnn-timing.json)

OpenCV 4.13.0 on the same machine rejected FP16 input to cv2.gemm and returned the exact identity product on the FP32/FP64 controls. The reviewed OpenCV 5.x core dispatcher likewise accepts FP32/FP64 real or complex for this operation. This check concerns core GEMM and does not cover every DNN or third-party backend. [OpenCV core dispatcher](https://github.com/opencv/opencv/blob/529546d011a0d87bc5592fb131e4b835e96f2d9f/modules/core/src/matmul.dispatch.cpp#L361)

Replay with NumPy and the macOS ARM64 MNN 3.6.2 wheel. The experiment used Python 3.12.9. All models are temporary local files.

```sh
python mnn_probe.py --n 512 --signed --interpreter embedded
python mnn_probe.py --n 512 --signed --interpreter gather
python mnn_probe.py --n 512 --walsh --interpreter embedded
python mnn_probe.py --n 512 --walsh --flip --interpreter embedded
python mnn_timing.py --signed-permutation
```
