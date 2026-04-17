# Progress

## Current Status

Current milestone is `core_claim`. The latest compute job reproduced the paper's central image-overfitting claim on real Kodak `kodim01` with the corrected hidden-weight-only Muon split, paper/official layer counts, full-batch optimization, and AlexNet LPIPS. The next submitted job expands the same core comparison to `kodim01` through `kodim06` to test whether the effect holds across a broader Kodak subset.

## What Works

- Implemented the paper's optimizer-level method: Muon orthogonalizes 2D hidden-layer weight updates with Newton-Schulz iterations and uses Adam for auxiliary parameters.
- Implemented the INR architectures used in the image-overfitting table: ReLU MLP, ReLU FFN, Gaussian MLP/FFN, SIREN, WIRE, and FINER.
- `method/train.py` writes method-agnostic prediction PNGs and `*_record.json` artifacts whenever it saves a best checkpoint.
- `eval/evaluate.py` independently scores saved records without importing `method/`, so future methods can reuse the same evaluation path.
- The real Kodak image suite is available in `data/kodak`, and `scripts/download.sh` contains verified original-source fetches.
- `validate.py --compare` passes after scoring schema cleanup and evaluation separation fixes.

## Packaging Fixes Made on 2026-04-17

- `eval/evaluate.py` no longer imports `method/`; it evaluates JSON records that point to target and prediction images.
- `method/train.py` now routes only hidden Linear weight matrices to Muon; input/output weights, encodings, and biases stay on auxiliary Adam as specified in the paper.
- `method/optimizer.py` now honors the explicit `use_muon` parameter-group flag instead of reclassifying every 2D tensor internally.
- `method/inr.py` now keeps FINER's input-dependent frequency modulation in the autograd graph.
- `method/inr.py` now uses the paper/released-code layer-count convention: the 5-layer ReLU MLP has three hidden-to-hidden layers (272,703 parameters) and the 4-layer ReLU FFN has two hidden-to-hidden layers after Fourier features (264,195 parameters).
- `method/metrics.py` and `eval/evaluate.py` now use LPIPS with the AlexNet backbone, matching the paper's released image-fitting code; `scripts/download.sh` caches the required AlexNet weights for offline compute nodes.
- `scoring/reference.json` and `scoring/scores.json` now use only metrics declared in the schema.
- `scoring/TARGETS.md` now lists only experiments that have score entries.
- `param_count` is included as the constraint metric for the optimizer-only claim.

## Deviations from Paper

- The current core claim is reproduced on one Kodak image, not the full 24-image Kodak average from Table 1.
- The next job expands to a six-image Kodak subset while keeping the paper's model sizes, optimizer routing, full-batch image fitting, and LPIPS backend.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.
- `/home/user/shared/datasets` was read-only in this session, so the real Kodak files were stored directly in tracked `data/kodak`; `scripts/download.sh` contains the verified original fetch URLs for fresh clones.

## Latest Compute Result

Job `0e62c2ba-6e2` completed successfully on real Kodak `kodim01` with the corrected paper-depth full-batch setup:

- ReLU MLP + Adam: PSNR 19.96, SSIM 0.3271, LPIPS 0.8194, 272,703 parameters
- ReLU MLP + Muon: PSNR 26.42, SSIM 0.7848, LPIPS 0.3329, 272,703 parameters
- ReLU FFN + Adam: PSNR 29.96, SSIM 0.9079, LPIPS 0.1207, 264,195 parameters

This supports the core claim: Muon substantially improves a vanilla ReLU MLP over Adam at the same parameter count and moves it close to the ReLU Fourier-feature baseline, without increasing the ReLU MLP parameter budget. The reproduced numbers are also plausible against the paper's `kodim01` Table 7 values and the Table 1 Kodak averages.

## Next Submitted Job

The next job reuses existing `kodim01` records and trains the same three core comparison methods on `kodim02` through `kodim06`. It skips any record already present, evaluates all artifacts under `checkpoints/core_fullbatch`, writes `scoring/scores.json`, and runs `python3 validate.py --compare`. If the same ordering holds across the expanded subset, the workspace can be promoted to `core_claim_plus`.

## What Remains

- Complete the six-image Kodak expansion for `core_claim_plus`.
- Optionally expand to all 24 Kodak images from Table 1.
- Optionally add audio overfitting as a secondary modality.
