# Progress

## Current Status

Current milestone remains `method_runs`. The latest compute job verified that the training/evaluation pipeline and hidden-weight-only Muon routing run end to end, but the audit against the paper's released code found the submitted architecture was too shallow. The next job restores the paper/official depth and full-batch fitting protocol before attempting the core claim again.

## What Works

- Implemented the paper's optimizer-level method: Muon orthogonalizes 2D weight updates with Newton-Schulz iterations and uses Adam for auxiliary parameters.
- Implemented the INR architectures used in the image-overfitting table: ReLU MLP, ReLU FFN, Gaussian MLP/FFN, SIREN, WIRE, and FINER.
- Existing checkpoints cover 14 Adam/Muon architecture configurations on five Kodak images, but Muon checkpoints from before 2026-04-17 used an overly broad parameter split. The 2026-04-17 fixed-split run used a shallow layer-count interpretation and should not be used for milestone claims above `method_runs`.
- The next submitted run regenerates the core claim from scratch on real Kodak `kodim01` with the corrected hidden-weight-only Muon split, paper/official layer counts, full-batch optimization, and AlexNet LPIPS.
- `validate.py --compare` passes after scoring schema cleanup and evaluation separation fixes.

## Packaging Fixes Made on 2026-04-17

- `eval/evaluate.py` no longer imports `method/`. It now evaluates method-agnostic JSON records pointing to target and prediction images.
- `method/train.py` writes prediction PNGs and `*_record.json` artifacts whenever it saves a best checkpoint.
- `method/export_records.py` exports legacy checkpoints to the new method-agnostic artifact format.
- `method/train.py` now routes only hidden Linear weight matrices to Muon; input/output weights, encodings, and biases stay on auxiliary Adam as specified in the paper.
- `method/optimizer.py` now honors the explicit `use_muon` parameter-group flag instead of reclassifying every 2D tensor internally.
- `method/inr.py` now keeps FINER's input-dependent frequency modulation in the autograd graph.
- `method/inr.py` now uses the paper/released-code layer-count convention: the 5-layer ReLU MLP has three hidden-to-hidden layers (272,703 parameters) and the 4-layer ReLU FFN has two hidden-to-hidden layers after Fourier features (264,195 parameters).
- `method/metrics.py` and `eval/evaluate.py` now use LPIPS with the AlexNet backbone, matching the paper's released image-fitting code; `scripts/download.sh` caches the required AlexNet weights for offline compute nodes.
- `data/kodak` now contains the real Kodak image suite fetched from the paper's cited `r0k.us` source instead of the earlier synthetic substitute.
- `scoring/reference.json` and `scoring/scores.json` now use only metrics declared in the schema.
- `scoring/TARGETS.md` now lists only experiments that have score entries.
- `param_count` is included as the constraint metric for the optimizer-only claim.

## Deviations from Paper

- The next run targets the minimum core claim on one Kodak image before expanding to all 24 images from Table 1.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.
- `/home/user/shared/datasets` was read-only in this session, so the real Kodak files were stored directly in tracked `data/kodak`; `scripts/download.sh` contains the verified original fetch URLs for fresh clones.

## Latest Compute Result

Job `4f0a7974-d68` completed successfully with the fixed Muon parameter split and real Kodak `kodim01`. It produced artifact-backed scores for the shallow configuration:

- ReLU MLP + Adam: PSNR 23.01, SSIM 0.5738, LPIPS 0.5509, 182,403 parameters
- ReLU MLP + Muon: PSNR 24.17, SSIM 0.6496, LPIPS 0.5087, 182,403 parameters
- ReLU FFN + Adam: PSNR 32.51, SSIM 0.9400, LPIPS 0.1231, 198,403 parameters

This confirms `method_runs` and shows Muon improves the vanilla ReLU MLP under that scaled configuration, but it does not support the paper's core claim. The official-code audit showed the shallow parameter counts were the wrong interpretation of the paper's layer counts, so these scores are superseded rather than milestone evidence.

## Next Submitted Job

The next job first asserts the restored paper/official ReLU MLP and ReLU FFN parameter counts, then trains ReLU MLP + Adam, ReLU MLP + Muon, and ReLU FFN + Adam with full-batch fitting on real Kodak `kodim01`, evaluates the prediction records, writes `scoring/scores.json`, and runs `python3 validate.py --compare` inside the compute container. If Muon substantially improves the ReLU MLP and approaches the ReLU FFN baseline while keeping the ReLU MLP parameter count fixed, the environment can be marked `core_claim`.

## What Remains

- Verify the corrected optimizer routing and new real-Kodak scores on the compute node.
- Optionally expand from five Kodak images to the full 24-image Kodak benchmark.
- Optionally add audio overfitting as a secondary modality.
