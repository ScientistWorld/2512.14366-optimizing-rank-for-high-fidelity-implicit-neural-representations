# Progress

## Current Status

Current milestone is `method_runs` after continuation-audit reset. The historical twelve-image real-Kodak run still supports the paper's central image-overfitting claim, but the active method now uses the paper's beta-0.9 setting and therefore needs fresh artifacts before restoring `core_claim`. The latest beta-0.9 compute job was cut off by the scheduler's 1-hour wall clock after completing `kodim01` through `kodim08`, so the workspace now has a trustworthy partial rerun plus a patched shard-based runner to finish `kodim09` through `kodim12`.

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

## Latest Beta-0.9 Partial Rerun

Job `c92b47d5-3f5` ran the fresh beta-0.9 Kodak rerun from scratch under `checkpoints/core_fullbatch_beta09` and was killed by the scheduler at the 3600-second job limit during `kodim09`; there were no NaNs, crashes, or optimizer path issues. The completed shared subset currently covers `kodim01` through `kodim08`, with these averages from the saved best-checkpoint records:

- ReLU MLP + Adam: PSNR 22.09, SSIM 0.4982, 272,703 parameters
- ReLU MLP + Muon: PSNR 28.97, SSIM 0.8255, 272,703 parameters
- ReLU FFN + Adam: PSNR 33.29, SSIM 0.9221, 264,195 parameters

This partial rerun already shows the expected ordering on multiple real images, but LPIPS-backed `scores.json` and the remaining four images still need a clean compute-node pass before the active milestone can be restored above `method_runs`.

## Fixes Made After Job `c92b47d5-3f5`

- `eval/evaluate.py` now aggregates experiment metrics only over the shared completed image set across methods, so interrupted sweeps cannot inflate or deflate one method by averaging over a different subset.
- `scripts/run.sh` now refreshes `scoring/scores.json` after each completed image triplet and limits each submission to a bounded number of incomplete Kodak images.
- `scripts/reproduce.sh` now loops over `scripts/run.sh` shards until every requested Kodak image has all three method records, preserving the end-to-end deliverable while keeping each compute submission under the cluster wall clock.

## Next Submitted Job

The next job resumes `checkpoints/core_fullbatch_beta09` from the partial state left by `c92b47d5-3f5`, completes `kodim09` through `kodim12`, refreshes `scoring/scores.json` after each completed image, and reruns `python3 validate.py --compare` once the shard is done.

## What Remains

- Complete the beta-0.9 twelve-image Kodak rerun and compare it with the earlier twelve-image aggregate.
- Continue from `kodim12` to `kodim18` and optionally the full 24-image Kodak benchmark from Table 1.
- Optionally add audio overfitting as a secondary modality.
