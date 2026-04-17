# Progress

## Current Status

Current milestone remains `method_runs` until the next submitted job verifies the repaired artifact/export/evaluation path on the compute node.

## What Works

- Implemented the paper's optimizer-level method: Muon orthogonalizes 2D weight updates with Newton-Schulz iterations and uses Adam for auxiliary parameters.
- Implemented the INR architectures used in the image-overfitting table: ReLU MLP, ReLU FFN, Gaussian MLP/FFN, SIREN, WIRE, and FINER.
- Existing checkpoints cover 14 Adam/Muon architecture configurations on five Kodak images.
- Existing reproduced core-claim aggregate: `relu_mlp_muon` reaches 28.49 dB PSNR versus `relu_mlp_adam` at 20.34 dB and `relu_ffn_adam` at 28.74 dB, with the same ReLU MLP parameter count for Adam and Muon.
- `validate.py --compare` passes after scoring schema cleanup and evaluation separation fixes.

## Packaging Fixes Made on 2026-04-17

- `eval/evaluate.py` no longer imports `method/`. It now evaluates method-agnostic JSON records pointing to target and prediction images.
- `method/train.py` writes prediction PNGs and `*_record.json` artifacts whenever it saves a best checkpoint.
- `method/export_records.py` exports legacy checkpoints to the new method-agnostic artifact format.
- `scoring/reference.json` and `scoring/scores.json` now use only metrics declared in the schema.
- `scoring/TARGETS.md` now lists only experiments that have score entries.
- `param_count` is included as the constraint metric for the optimizer-only claim.

## Deviations from Paper

- Current reproduced scores are averaged over five Kodak images, not all 24 images from Table 1.
- Some learning rates differ from the paper's reported sweep winners because the original ReLU Muon learning rate caused collapse in earlier runs; the working ReLU MLP Muon setting uses `muon_lr=0.02`.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.

## Next Submitted Job

The next job exports existing checkpoints into prediction records, runs the method-agnostic evaluator, writes `scoring/scores.json`, and runs `python3 validate.py --compare` inside the compute container. If it succeeds, the environment can be marked `core_claim`.

## What Remains

- Verify the new export/evaluation path on the compute node.
- Optionally expand from five Kodak images to the full 24-image Kodak benchmark.
- Optionally add audio overfitting as a secondary modality.
