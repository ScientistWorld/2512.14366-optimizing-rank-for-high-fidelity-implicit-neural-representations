# Progress

## Current Status

Current milestone is `core_claim_plus` after continuation audit. The corrected beta-0.9 run has complete artifact-backed results for all 24 real Kodak images (`kodim01` through `kodim24`), and `python3 validate.py --compare` passed on the compute node after the final shard. The workspace is packaged as a reusable research gym for the paper's core image-overfitting claim.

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

- The completed core claim is reproduced on the full 24-image Kodak average from Table 1, but only for the three methods needed to test the paper's central optimizer-only ReLU MLP claim.
- The active run uses `checkpoints/core_fullbatch_beta09` after the Muon beta correction, keeping the paper's model sizes, optimizer routing, full-batch image fitting, and LPIPS backend.
- Audio, SDF, CT, SISR, and NeRF experiments are documented from the paper but not reproduced in this workspace yet.
- `/home/user/shared/datasets` was read-only in this session, so the real Kodak files were stored directly in tracked `data/kodak`; `scripts/download.sh` contains the verified original fetch URLs for fresh clones.

## Historical Compute Result

Job `b35f5787-40a` completed successfully on real Kodak `kodim01` through `kodim12` with the corrected paper-depth full-batch setup:

- ReLU MLP + Adam: PSNR 22.73, SSIM 0.5423, LPIPS 0.6548, 272,703 parameters
- ReLU MLP + Muon: PSNR 30.53, SSIM 0.8453, LPIPS 0.2718, 272,703 parameters
- ReLU FFN + Adam: PSNR 33.78, SSIM 0.9205, LPIPS 0.1007, 264,195 parameters

This historically supported `core_claim_plus`: Muon substantially improved a vanilla ReLU MLP over Adam at the same parameter count on multiple images and moved it close to the ReLU Fourier-feature baseline, without increasing the ReLU MLP parameter budget. Because the active implementation now uses the paper's beta-0.9 setting, fresh beta-0.9 artifacts are required before restoring `core_claim` or `core_claim_plus`.

## Latest Beta-0.9 Rerun

The corrected beta-0.9 Kodak rerun under `checkpoints/core_fullbatch_beta09` now has complete final-checkpoint-backed records for all 24 Kodak images (`kodim01` through `kodim24`), with all three core methods present for each completed image. The current `scoring/scores.json` aggregate is:

- ReLU MLP + Adam: PSNR 22.78, SSIM 0.5475, LPIPS 0.6517, 272,703 parameters
- ReLU MLP + Muon: PSNR 29.55, SSIM 0.8361, LPIPS 0.3048, 272,703 parameters
- ReLU FFN + Adam: PSNR 33.69, SSIM 0.9196, LPIPS 0.1074, 264,195 parameters

This restores `core_claim_plus`: the paper's actual Muon update rule substantially improves a vanilla ReLU MLP over Adam at the same parameter count across multiple real Kodak images, and moves the MLP close to the Fourier-feature Adam baseline.

## Fixes Made After Job `57a728de-b07`

- Job `57a728de-b07` was killed by the scheduler's 3600-second timeout, not by NaNs or optimizer divergence.
- The job completed `kodim13` through `kodim17`; `kodim18` had intermediate best-checkpoint records but no final checkpoints, and the stricter audit also found an older partial `kodim09` Adam record.
- `method/train.py` now marks records as incomplete while training is in progress and adds completion metadata only after writing the final checkpoint.
- `eval/evaluate.py`, `scripts/run.sh`, and `scripts/reproduce.sh` now require the matching `*_final.pt` checkpoint before counting a record as complete.
- The default shard size was initially reduced to two incomplete images per job to repair partial artifacts safely.

## Latest Compute Result

Job `105a6a82-9d5` completed successfully. It completed all three methods on `kodim23` and `kodim24`, refreshed `scoring/scores.json`, and passed `python3 validate.py --compare` on the compute node. A duplicate final-shard job directory, `212c0d0a-74d`, shows the same completed 24-image aggregate and validation pass.

## Final Packaging Audit

- `scripts/run.sh` is again the canonical resumable shard runner: it trains missing `relu_mlp_adam`, `relu_mlp_muon`, and `relu_ffn_adam` records for bounded Kodak shards, then refreshes `scores.json`, `scores_train.json`, and `scores_test.json`.
- `scripts/reproduce.sh` delegates to `scripts/run.sh` until all requested Kodak images have complete records and final checkpoints.
- Generated `jobs/` scheduler artifacts were removed from git tracking; `jobs/` remains ignored.
- Local `bash -n` checks and `python3 validate.py --compare` pass after this cleanup.

## Fixes Made After Job `c92b47d5-3f5`

- `eval/evaluate.py` now aggregates experiment metrics only over the shared completed image set across methods, so interrupted sweeps cannot inflate or deflate one method by averaging over a different subset.
- `scripts/run.sh` now refreshes `scoring/scores.json` after each completed image triplet and limits each submission to a bounded number of incomplete Kodak images.
- `scripts/reproduce.sh` now loops over `scripts/run.sh` shards until every requested Kodak image has all three method records, preserving the end-to-end deliverable while keeping each compute submission under the cluster wall clock.

## What Remains

- Additional Table 1 architectures and other paper modalities (audio, SDF, CT, SISR, and NeRF) remain unreproduced.
- The current gym intentionally focuses on the central image-overfitting claim: Muon improves a vanilla ReLU MLP while preserving the ReLU MLP parameter budget.

## Final Verification Notes

- Final verification restored `scripts/run.sh` as the canonical resumable core runner used by `scripts/reproduce.sh`.
- The unreproduced secondary ReLU FFN + Muon job path was removed from the final package so `reference.json`, `scores.json`, and `EXPERIMENTS.md` describe the same completed gym surface.
- `scoring/reference.json` now weights the two scored experiments at 0.7 and 0.3, so the primary full-Kodak reconstruction benchmark remains the dominant gym objective after renormalization.
- `eval/`, `eval/train/`, and `eval/test/` now enumerate all compatible method artifact records instead of filtering to the reproduced paper method identifiers, preserving the evaluator contract for future scientist agents.
