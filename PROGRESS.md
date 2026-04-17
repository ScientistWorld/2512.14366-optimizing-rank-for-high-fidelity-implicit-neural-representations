# Progress

## Current Status

Current milestone remains `method_runs` until the next submitted job verifies the repaired optimizer routing, corrected architecture depth, and artifact-backed scores on the compute node.

## What Works

- Implemented the paper's optimizer-level method: Muon orthogonalizes 2D weight updates with Newton-Schulz iterations and uses Adam for auxiliary parameters.
- Implemented the INR architectures used in the image-overfitting table: ReLU MLP, ReLU FFN, Gaussian MLP/FFN, SIREN, WIRE, and FINER.
- Existing checkpoints cover 14 Adam/Muon architecture configurations on five Kodak images, but Muon checkpoints from before 2026-04-17 used an overly broad parameter split and the cancelled 2026-04-17 run used an over-deep MLP. They should not be used for milestone claims.
- The next submitted run regenerates the core claim from scratch on real Kodak `kodim01` with the corrected hidden-weight-only Muon split and paper-matching parameter counts.
- `validate.py --compare` passes after scoring schema cleanup and evaluation separation fixes.

## Packaging Fixes Made on 2026-04-17

- `eval/evaluate.py` no longer imports `method/`. It now evaluates method-agnostic JSON records pointing to target and prediction images.
- `method/train.py` writes prediction PNGs and `*_record.json` artifacts whenever it saves a best checkpoint.
- `method/export_records.py` exports legacy checkpoints to the new method-agnostic artifact format.
- `method/train.py` now routes only hidden Linear weight matrices to Muon; input/output weights, encodings, and biases stay on auxiliary Adam as specified in the paper.
- `method/optimizer.py` now honors the explicit `use_muon` parameter-group flag instead of reclassifying every 2D tensor internally.
- `method/inr.py` now keeps FINER's input-dependent frequency modulation in the autograd graph.
- `method/inr.py` now uses the paper's layer-count convention: ReLU MLP has 182,403 parameters and ReLU FFN has 198,403 parameters in the Kodak setup.
- `data/kodak` now contains the real Kodak image suite fetched from the paper's cited `r0k.us` source instead of the earlier synthetic substitute.
- `scoring/reference.json` and `scoring/scores.json` now use only metrics declared in the schema.
- `scoring/TARGETS.md` now lists only experiments that have score entries.
- `param_count` is included as the constraint metric for the optimizer-only claim.

## Deviations from Paper

- The next run targets the minimum core claim on one Kodak image before expanding to all 24 images from Table 1.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.
- `/home/user/shared/datasets` was read-only in this session, so the real Kodak files were stored directly in tracked `data/kodak`; `scripts/download.sh` contains the verified original fetch URLs for fresh clones.

## Next Submitted Job

The previous submitted job was cancelled after ReLU MLP + Muon collapsed under the over-deep MLP implementation. The next job first asserts the paper's ReLU MLP and ReLU FFN parameter counts, then trains ReLU MLP + Adam, ReLU MLP + Muon, and ReLU FFN + Adam on real Kodak `kodim01`, evaluates the prediction records, writes `scoring/scores.json`, and runs `python3 validate.py --compare` inside the compute container. If Muon improves the ReLU MLP and approaches the ReLU FFN baseline, the environment can be marked `core_claim`.

## What Remains

- Verify the corrected optimizer routing and new real-Kodak scores on the compute node.
- Optionally expand from five Kodak images to the full 24-image Kodak benchmark.
- Optionally add audio overfitting as a secondary modality.
