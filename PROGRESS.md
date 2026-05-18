# Progress

## Current Status

Current milestone is `method_runs` after continuation-audit reset. The latest completed compute job reproduced the paper's central image-overfitting claim on real Kodak `kodim01` through `kodim12` with the corrected hidden-weight-only Muon split, paper/official layer counts, full-batch optimization, and AlexNet LPIPS, but those artifacts predate the beta-0.9 correction. A queued `kodim18` expansion was cancelled before it started, and the next submitted job regenerates the twelve-image comparison in a fresh artifact tree after aligning Muon's momentum beta to the paper's Appendix A value of 0.9.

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
- `method/optimizer.py` and `method/train.py` now use Muon beta 0.9 and auxiliary Adam betas `(0.9, 0.999)`, matching Appendix A.
- `method/inr.py` now keeps FINER's input-dependent frequency modulation in the autograd graph.
- `method/inr.py` now uses the paper/released-code layer-count convention: the 5-layer ReLU MLP has three hidden-to-hidden layers (272,703 parameters) and the 4-layer ReLU FFN has two hidden-to-hidden layers after Fourier features (264,195 parameters).
- `method/metrics.py` and `eval/evaluate.py` now use LPIPS with the AlexNet backbone, matching the paper's released image-fitting code; `scripts/download.sh` caches the required AlexNet weights for offline compute nodes.
- `scoring/reference.json` and `scoring/scores.json` now use only metrics declared in the schema.
- `scoring/TARGETS.md` now lists only experiments that have score entries.
- `param_count` is included as the constraint metric for the optimizer-only claim.
- `environment/container.def` no longer references a previous workspace's absolute host paths for LPIPS files; it now depends only on pip-installed LPIPS weights and the offline Torch cache under `data/downloads/torch`.

## Deviations from Paper

- The completed core claim was reproduced on twelve Kodak images, not the full 24-image Kodak average from Table 1.
- The next job reruns `kodim01` through `kodim12` in `checkpoints/core_fullbatch_beta09` after the Muon beta correction, keeping the paper's model sizes, optimizer routing, full-batch image fitting, and LPIPS backend.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.
- `/home/user/shared/datasets` was read-only in this session, so the real Kodak files were stored directly in tracked `data/kodak`; `scripts/download.sh` contains the verified original fetch URLs for fresh clones.

## Latest Compute Result

Job `b35f5787-40a` completed successfully on real Kodak `kodim01` through `kodim12` with the corrected paper-depth full-batch setup:

- ReLU MLP + Adam: PSNR 22.73, SSIM 0.5423, LPIPS 0.6548, 272,703 parameters
- ReLU MLP + Muon: PSNR 30.53, SSIM 0.8453, LPIPS 0.2718, 272,703 parameters
- ReLU FFN + Adam: PSNR 33.78, SSIM 0.9205, LPIPS 0.1007, 264,195 parameters

This historically supported `core_claim_plus`: Muon substantially improved a vanilla ReLU MLP over Adam at the same parameter count on multiple images and moved it close to the ReLU Fourier-feature baseline, without increasing the ReLU MLP parameter budget. Because the active implementation now uses the paper's beta-0.9 setting, fresh beta-0.9 artifacts are required before restoring `core_claim` or `core_claim_plus`.

## Next Submitted Job

The previous expansion job was cancelled while still queued, so it produced no new artifacts. The next job trains the same three core comparison methods on `kodim01` through `kodim12` under `checkpoints/core_fullbatch_beta09`, evaluates that fresh artifact tree, writes `scoring/scores.json`, and runs `python3 validate.py --compare`.

## What Remains

- Complete the beta-0.9 twelve-image Kodak rerun and compare it with the earlier twelve-image aggregate.
- Continue from `kodim12` to `kodim18` and optionally the full 24-image Kodak benchmark from Table 1.
- Optionally add audio overfitting as a secondary modality.
