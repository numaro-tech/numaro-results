#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 materialize_fixtures.py
if [ "${1:-}" = "--fp64-only" ]; then
    python3 video_gpu_controls_fp64.py
    python3 verify_against_archive.py video_gpu_controls_fp64
else
    clang++ -std=c++17 -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal \
        video_gpu_horizon.mm -o video_gpu_horizon.dylib
    python3 video_gpu_controls.py
    python3 video_gpu_controls_fp64.py
    python3 video_gpu_horizon.py
    python3 verify_against_archive.py
fi
