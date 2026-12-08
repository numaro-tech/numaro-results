# FP16 rounding, routing and MNN replay

The mathematical results and proofs are in rounded-input-channel/RESULT.md and rounded-input-channel/routing-law/ROUTING.md. The MNN experiment and timing protocol are in rounded-input-channel/routing-law/MNN.md. The recorded JSON files accompany their source scripts. Run replays in an extracted copy; scripts write fresh results beside their sources.

With Python 3.12, NumPy and SciPy, run from the archive root:

    python rounded-input-channel/verify_channel.py
    python rounded-input-channel/routing-law/verify.py

For the CPU package comparison, use the macOS ARM64 MNN 3.6.2 wheel. From rounded-input-channel/routing-law run:

    python mnn_probe.py --n 512 --signed --interpreter embedded
    python mnn_probe.py --n 512 --signed --interpreter gather
    python mnn_timing.py --signed-permutation

The Metal experiments use PyTorch 2.9.1 on Apple Silicon. From rounded-input-channel run:

    python metal.py
    python panels.py --confirmation
    python kernel_budget.py

The timing scripts measure the local machine. The recorded results used an Apple M4 Max and NumPy 2.2.6.
