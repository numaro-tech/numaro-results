# Relax-and-Gate: macro-placement research artifacts

Frozen placer: f264d1f8e0cd6efb82b72f260a87e1ab566f0a21
Results and later verifier: e80414af564a6f309189ecfb184201e638d0b652
Source repository: unnir/autoresearch, tasks/macro_placement.

This is a focused release of the frozen algorithm, standalone verifier, complete
900-second placements, all three 300-second placement sweeps, and selected campaign
evidence. It is not a copy of the full private research repository or all run logs.
Coordinates are embedded in each results.json under rows[].positions.

## Recorded results

900-second nominal search budget, seed 0, all 17 circuits: 0.936626999225 mean proxy.
300-second nominal search budget, seeds 0/1/2: 0.947672286085 mean proxy.
All 68 stored placements are marked legal with zero overlaps and out-of-bounds macros.
Budgets refer to search; elapsed times also include setup and final checks.

The campaign reports standalone verification against the reference TILOS evaluator.
Website preparation checks stored score arithmetic and aggregates, not a new GPU
or OpenROAD run. Numaro is not an officially verified competition entrant.

## Dependencies and verification

Use Python 3.11 on Linux. Original GPU environment: PyTorch 2.4.1+cu124,
CUDA 12.4, NVIDIA L40S. Install numpy and the reference evaluator's requirements.
For new placements, install the matching CUDA-enabled PyTorch build.

Put the public challenge checkout at ./challenge (not included here):

    git clone https://github.com/partcleda/macro-place-challenge-2026 challenge
    git -C challenge checkout 996193c83eaad151e5ae3fb166cedbd83372d060
    git -C challenge submodule update --init external/MacroPlacement

The campaign manifest identifies the evaluator as partcleda/MacroPlacement,
branch fix-scientific-notation-parsing, plc_client_os.py SHA-256 prefix
49e5d0bb58fcb8e9. Match this evaluator before interpreting numerical agreement.
Third-party challenge/evaluator code and benchmark data retain their own licenses.

From this directory:

    python verify.py artifacts/final900/results.json
    python verify.py artifacts/seeds300/results.json

The later verify.py handles the multi-seed rows schema. verify-frozen.py preserves
the original verifier at the method freeze, which expects the earlier circuits schema.
Neither verifier imports the placement search code.

To rebuild benchmark tensors and run a fresh GPU placement:

    python mpx/extract.py
    python mpx/validate.py ibm01
    python run_full.py --circuits ibm01 --budget 300 --seeds 0 --tag repro
    python verify.py artifacts/repro/results.json

best_params.json contains the exact parameters recorded with the released runs.

## Campaign evidence

paper/data/verdicts_macro_placement.jsonl records verdicts used for the paper's
paired interventions. interventions.json is a transcription of that evidence.
Raw intervention run logs did not survive. The manuscript records twelve rejected
search ideas, eight measurement failures, and a retracted timing claim.

The six-placement ariane136 physical study is in artifacts/ppa_sweep/results.json.
Only its power correlation is significant at p < 0.05. Timing is not binding.

SHA256SUMS lists the exact bytes of the files in this package.
