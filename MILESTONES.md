# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-04 07:38] - none
- Read the paper and drafted the method-agnostic problem and evaluation briefings.
- Identified the core claim: Muon-trained ReLU MLP INRs improve image overfitting quality while keeping the ReLU MLP parameter budget fixed.

### [2026-04-16 22:16] - method_runs
- Implemented the paper's INR architectures and Muon optimizer path in `method/`.
- Completed end-to-end Kodak image overfitting runs on a reduced image subset.
- Existing results show ReLU MLP + Muon improves over ReLU MLP + Adam on the reproduced subset, but the repaired method-agnostic artifact/evaluation path still needs compute-node verification before claiming `core_claim`.

### [2026-04-17 04:33] - method_runs
- Reworked evaluation so `eval/` scores saved prediction artifacts without importing `method/`.
- Added checkpoint export code to render legacy method checkpoints into reusable prediction records.
- Updated scoring files so every target has matching reference and reproduced score entries, including the parameter-count constraint.

### [2026-04-17 04:40] - method_runs
- Audited the continuation workspace and found the previous Muon parameter split was too broad: input/output weight matrices were also receiving Muon updates.
- Fixed the optimizer routing so only hidden Linear weights use Muon and auxiliary Adam handles input/output weights and biases, matching the paper.
- Replaced the synthetic Kodak substitute with the real Kodak image suite from the verified `r0k.us` source.
- Prepared a new compute job to regenerate the core-claim scores from scratch on real Kodak `kodim01`.

### [2026-04-17 05:09] - method_runs
- Cancelled the first repaired compute run after logs showed the Muon trajectory collapsed while the Adam baseline trained normally.
- Initially interpreted the parameter-count mismatch as an extra hidden-to-hidden layer and submitted a shallower smoke run with assertions.
- The later official-code audit superseded this interpretation; the shallower smoke run remains useful only as an end-to-end method-runs check.

### [2026-04-17 06:12] - method_runs
- Completed the fixed-split real-Kodak run end to end: ReLU MLP + Muon improved over ReLU MLP + Adam on `kodim01`, but stayed far below the ReLU FFN + Adam baseline.
- Audited the paper's released code and found the prior layer-count correction was wrong: the paper's 5-layer MLP has three hidden-to-hidden layers, and the 4-layer FFN has two hidden-to-hidden layers after Fourier features.
- Restored the paper/official layer counts, switched the next core run to full-batch image fitting, and updated LPIPS to the released code's AlexNet backend.

### [2026-04-17 06:13] - core_claim
- Completed the paper-depth, full-batch real-Kodak `kodim01` run with artifact-backed evaluation.
- ReLU MLP + Muon reached PSNR 26.42, SSIM 0.7848, LPIPS 0.3329 at 272,703 parameters, versus ReLU MLP + Adam at PSNR 19.96, SSIM 0.3271, LPIPS 0.8194 with the same parameter count.
- ReLU FFN + Adam reached PSNR 29.96, SSIM 0.9079, LPIPS 0.1207 at 264,195 parameters, so the reproduced Muon MLP substantially closes the gap while preserving the paper's parameter-count constraint.
- `python3 validate.py --compare` passed on the compute node; the next job expands the same comparison to `kodim01` through `kodim06` for `core_claim_plus`.

### [2026-04-17 06:52] - core_claim_plus
- Completed the six-image real-Kodak expansion on `kodim01` through `kodim06` with the same paper-depth, full-batch protocol.
- Aggregate ReLU MLP + Muon reached PSNR 29.53, SSIM 0.8196, LPIPS 0.2893 at 272,703 parameters, versus ReLU MLP + Adam at PSNR 23.10, SSIM 0.5188, LPIPS 0.6526 with the same parameter count.
- ReLU FFN + Adam reached PSNR 33.38, SSIM 0.9191, LPIPS 0.1022 at 264,195 parameters; Muon preserved the paper's optimizer-only parameter constraint and reproduced the expected ordering on multiple images.
- `python3 validate.py --compare` passed on the compute node; the next job extends the same cached-artifact run to `kodim12`.

### [2026-04-17 07:40] - core_claim_plus
- Completed the twelve-image real-Kodak expansion on `kodim01` through `kodim12`.
- Aggregate ReLU MLP + Muon reached PSNR 30.53, SSIM 0.8453, LPIPS 0.2718 at 272,703 parameters, versus ReLU MLP + Adam at PSNR 22.73, SSIM 0.5423, LPIPS 0.6548 with the same parameter count.
- ReLU FFN + Adam reached PSNR 33.78, SSIM 0.9205, LPIPS 0.1007 at 264,195 parameters; the ReLU MLP Muon score is now within the same scale as the paper's full Kodak average while preserving the parameter constraint.
- `python3 validate.py --compare` passed on the compute node; the next job extends the same cached-artifact run to `kodim18`.

### [2026-04-17 10:44] - core_claim_plus
- The queued `kodim18` expansion was cancelled before it started, so it produced no new artifacts.
- Corrected Muon's momentum beta from 0.95 to 0.9 and the default auxiliary Adam betas to `(0.9, 0.999)`, matching Appendix A.
- Prepared a fresh `checkpoints/core_fullbatch_beta09` six-image rerun so the corrected optimizer results are not mixed with earlier artifacts.

### [2026-04-17 10:48] - method_runs
- Continuation audit reset the active milestone below the prior `core_claim` as required.
- The implementation is real and method-specific, and the previous scores are plausible, but the current beta-0.9 method has not yet produced fresh compute-node scores.
- Submitting a beta-0.9 six-image Kodak run to restore `core_claim` or `core_claim_plus` from corrected artifacts.

### [2026-05-18 17:20] - method_runs
- Removed a stale `%files` dependency from `environment/container.def` that pointed at an older host workspace path and would have broken fresh container builds.
- The container now relies on pip-packaged LPIPS weights plus the offline AlexNet cache populated by `scripts/download.sh`, which matches the runtime path used by `method/` and `eval/`.
- The immediate packaging blocker for the corrected beta-0.9 rerun is resolved, and the continuation audit below expands that rerun to a twelve-image subset.

### [2026-05-18 17:20] - method_runs
- Continuation audit confirmed that `method/` still implements the paper's actual optimizer-level method: Muon orthogonalizes hidden 2D weight updates with Newton-Schulz iterations while Adam handles the auxiliary parameters.
- `eval/` remains method-agnostic and scores saved prediction records rather than rerunning training, so the existing twelve-image scores are honest even though they predate the beta-0.9 correction.
- To push beyond the restored minimum, the next submission upgrades the fresh beta-0.9 rerun from six Kodak images to `kodim01` through `kodim12`, targeting `core_claim_plus` if the job completes cleanly.

### [2026-05-18 18:35] - method_runs
- The first fresh beta-0.9 twelve-image rerun was killed by the scheduler's 3600-second wall clock, not by optimizer instability or a data bug.
- Before timeout it completed all three methods on `kodim01` through `kodim08`, where the saved best-checkpoint records already show ReLU MLP + Muon averaging PSNR 28.97 and SSIM 0.8255 versus ReLU MLP + Adam at PSNR 22.09 and SSIM 0.4982 on the shared eight-image subset.
- Fixed an evaluation honesty bug exposed by the interrupted run: `eval/evaluate.py` now aggregates only over the shared completed image set across methods, so partial sweeps cannot compare different image subsets.
- Updated `scripts/run.sh` and `scripts/reproduce.sh` to process the Kodak sweep in resumable shards, refresh `scoring/scores.json` after each completed image, and finish the remaining `kodim09` through `kodim12` images in the next submission.

### [2026-05-22 14:00] - core_claim_plus
- Verified that the corrected beta-0.9 artifact tree contains complete records for `kodim01` through `kodim12` for ReLU MLP + Adam, ReLU MLP + Muon, and ReLU FFN + Adam.
- `python3 validate.py --compare` passed with method-agnostic artifact evaluation and import-separation checks.
- The twelve-image aggregate restores `core_claim_plus`: ReLU MLP + Muon reached PSNR 30.05, SSIM 0.8388, LPIPS 0.2884 at 272,703 parameters, versus ReLU MLP + Adam at PSNR 22.57, SSIM 0.5378, LPIPS 0.6634 at the same parameter count.
- Prepared the next shard to extend the same corrected run to `kodim18`.

### [2026-05-22 14:13] - core_claim_plus
- Continuation audit found the implementation real and method-specific: Muon orthogonalizes hidden weight updates with Newton-Schulz iterations while Adam handles auxiliary parameters.
- Confirmed the evaluator is independent from `method/`, consumes saved prediction records, and `scripts/evaluate.sh`/`python3 validate.py --compare` pass on the current artifacts.
- Extended the default reproducible Kodak target to all 24 images; the next submitted shard processes the first six incomplete images while preserving the completed twelve-image result.

### [2026-05-22 15:07] - core_claim_plus
- Job `57a728de-b07` was killed by the one-hour scheduler timeout, but it completed new artifact-backed runs through `kodim17`.
- The stricter completion audit found one older partial `kodim09` Adam record, so the current complete-artifact aggregate covers 16 images and still supports `core_claim_plus`: ReLU MLP + Muon reaches PSNR 29.46 and LPIPS 0.3119 versus ReLU MLP + Adam at PSNR 22.75 and LPIPS 0.6706 with the same 272,703 parameters.
- Fixed the resumability contract so partial best-checkpoint records from interrupted jobs are not counted complete unless the matching final checkpoint exists.
- Reduced the default shard size to two incomplete images and prepared the next job to repair incomplete `kodim09`/`kodim18` methods and advance the full-Kodak sweep.

### [2026-05-22 15:23] - core_claim_plus
- Job `c899715e-0c9` completed successfully and repaired all known partial artifacts: `kodim09` Adam now has a final checkpoint, and `kodim18` has all three core methods.
- The corrected beta-0.9 aggregate now covers 18 real Kodak images: ReLU MLP + Muon reaches PSNR 29.57 and LPIPS 0.3090 versus ReLU MLP + Adam at PSNR 22.75 and LPIPS 0.6662 with the same 272,703 parameters.
- `python3 validate.py --compare` passed on the compute node after artifact-backed scoring.
- Increased the next shard size to four incomplete images, targeting `kodim19` through `kodim22` while staying below the earlier six-image timeout point.

### [2026-05-22 16:05] - core_claim_plus
- Job `f7159dfb-be9` completed successfully and added complete final-checkpoint-backed records for `kodim19` through `kodim22`.
- The corrected beta-0.9 aggregate now covers 22 real Kodak images: ReLU MLP + Muon reaches PSNR 29.49 and LPIPS 0.3097 versus ReLU MLP + Adam at PSNR 22.75 and LPIPS 0.6573 with the same 272,703 parameters.
- `python3 validate.py --compare` passed on the compute node after the 22-image artifact-backed scoring update.
- Reduced the next shard size to two incomplete images so the next job can finish the full 24-image Kodak Table 1 subset with `kodim23` and `kodim24`.

### [2026-05-22 16:36] - core_claim_plus
- Job `105a6a82-9d5` completed successfully and finished the corrected beta-0.9 Kodak core comparison on all 24 real Kodak images.
- The final full-Kodak aggregate is ReLU MLP + Muon PSNR 29.55 and LPIPS 0.3048 versus ReLU MLP + Adam PSNR 22.78 and LPIPS 0.6517 at the same 272,703-parameter budget.
- ReLU FFN + Adam reaches PSNR 33.69 and LPIPS 0.1074 at 264,195 parameters, so the reproduced Muon ReLU MLP substantially closes the gap to the Fourier-feature baseline while preserving the optimizer-only parameter-count constraint.
- `python3 validate.py --compare` passed on the compute node with method-agnostic artifact evaluation and import-separation checks.

### [2026-05-22 16:57] - core_claim_plus
- Audited the final package and restored `scripts/run.sh` as the canonical resumable shard runner so fresh reproductions train missing Kodak artifacts before scoring.
- Updated `scoring/EXPERIMENTS.md` to match the completed all-24-image Kodak artifact set.
- Removed generated `jobs/` scheduler artifacts from git tracking while keeping them ignored.
- Local `bash -n` checks and `python3 validate.py --compare` pass after packaging cleanup.

### [2026-05-22 16:59] - core_claim_plus
- Final verifier audit confirmed the full-Kodak artifact-backed scores still validate at `core_claim_plus`.
- Rewrote from-scratch-facing problem, evaluation, experiment, target, constraint, and direction docs to remove method-specific leakage while preserving the benchmark rules.
- Cleaned tracked root/generated artifacts from the repository index and kept them ignored for future runs.

### [2026-05-22 17:05] - core_claim_plus
- Audited the completed package and confirmed `python3 validate.py --compare` still passes with the full-Kodak core comparison.
- Added a separate secondary scoring path for the ReLU FFN Adam-vs-Muon Table 1 claim so partial secondary sweeps cannot shrink the completed 24-image core aggregate.
- Prepared the next GPU shard to train ReLU FFN + Muon on `kodim01` and `kodim02`; no higher milestone is claimed until those artifacts finish and validate.

### [2026-05-22 17:08] - core_claim_plus
- Final verification found the secondary shard had been left wired into `scripts/run.sh`, which would have broken fresh end-to-end reproduction.
- Restored `scripts/run.sh` as the canonical core Kodak shard runner and removed the unreproduced secondary scoring path from the final package.
- Updated the evaluator to score every compatible method artifact rather than filtering to reproduced paper method identifiers.
- Kept the milestone at `core_claim_plus` because the full 24-image artifact-backed core comparison still validates and supports the central claim.

### [2026-12-19 19:40] - core_claim_plus
- Hardened the hidden test (see `HARDENING.md`). It now renders submitted weights of the two fixed architectures and computes every metric from its own ground truth. It uses a fixed image list, failed values for missing or invalid outputs, frozen baselines and a pinned LPIPS backbone.
- Added the ReLU FFN + Muon row as a scored generality experiment, trained on all 24 images. On all 24 images the paper's claim reproduces in its direction:
  - ReLU MLP: Adam 22.79 → Muon 29.58 dB (paper: 22.83 → 30.04);
  - ReLU FFN: Adam 33.76 → Muon 41.03 dB (paper: 31.21 → 40.34).
- All redteam shortcuts now score worst or equal to the reference. Honest improvements tuned on the train slice score higher by more than seed noise.
- `scripts/run.sh` is the reference pipeline again. It was rerun on two images: the rerun lands within seed noise of the reference, and is bit-identical only on the same GPU type.
