# Isolated replay audit

The copied sources ran on Apple M4 Max, macOS 15.6.1, NumPy 2.2.6 and PyTorch 2.9.1.
All 15 transformed Horizon coefficient triples matched the original full packed archive exactly.
All 104,976 Metal Horizon entries matched the independent CPU linear evaluator bitwise.
Both fixtures were independently decoded from the pinned source using OpenCV 4.10.0.84.

## Pixel hashes

45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf 21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6
e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3

## Archived accuracy comparisons

video_gpu_controls original fixture match
video_gpu_controls original cases match
video_gpu_controls original summaries match
video_gpu_controls fresh fixture match
video_gpu_controls fresh cases match
video_gpu_controls fresh summaries match
video_gpu_controls_fp64 original cases match
video_gpu_controls_fp64 original summaries match
video_gpu_controls_fp64 fresh cases match
video_gpu_controls_fp64 fresh summaries match
video_gpu_horizon original fixture match
video_gpu_horizon original cases match
video_gpu_horizon original cpuParity match
video_gpu_horizon original aggregates match
video_gpu_horizon fresh fixture match
video_gpu_horizon fresh cases match
video_gpu_horizon fresh cpuParity match
video_gpu_horizon fresh aggregates match
video_gpu_controls_detector original cases match
video_gpu_controls_detector original changed match
video_gpu_controls_detector original all_parity_cases match
video_gpu_controls_detector fresh cases match
video_gpu_controls_detector fresh changed match
video_gpu_controls_detector fresh all_parity_cases match
video_gpu_controls_unified original cases match
video_gpu_controls_unified original summaries match
video_gpu_controls_unified fresh cases match
video_gpu_controls_unified fresh summaries match

## Resident-input/output sensitivity

All six experiments were repeated from a fresh candidate ZIP extraction with the updated detector. Both resident panels matched all 144 peak checks against the newly regenerated unified run and the archived resident results. The resident replay collected 11 synchronized samples per method and per fixture.
