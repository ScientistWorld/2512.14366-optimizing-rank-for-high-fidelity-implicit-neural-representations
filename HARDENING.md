# HARDENING: iteration 11

Gym: implicit neural representations of the Kodak images, trained with orthogonalized updates (Muon) versus Adam (arXiv 2512.14366). This iteration hardens the hidden test (`scripts/evaluate_test.sh`, `eval/test/`) against the shortcuts in `REDTEAM.md`, and keeps a genuinely better training procedure scoring higher.

Every number below comes from job `6cd7eaad-1d2`:
- the per-scenario table is in `redteam/iter11/RESULTS.md`;
- the raw hidden-test outputs are in `redteam/iter11/results/<scenario>/`;
- the scenario code is in `redteam/iter11/scenarios.py`.

Each scenario puts an agent-side state in place under `checkpoints/`, runs `bash scripts/evaluate_test.sh` with no arguments, keeps the score file and restores the gym.

**How gains are computed.** Gains use the same proxy rank as `REDTEAM.md`:
- Each metric's improvement in the better direction, times |coefficient|, divided by a fixed scale: PSNR 1 dB, edge PSNR 1 dB, SSIM 0.02, LPIPS 0.03, colour MAE 0.002.
- The two experiments are then combined with their weights, 0.7 and 0.3.
- "MLP exp" is the gain of experiment `image_overfitting_kodak` alone. It is comparable to the "proposed" gain in `REDTEAM.md`.
- The real ranker normalizes by the spread across attempts instead. The sign of a gain does not depend on the scale whenever all metrics move the same way, which holds for every row below except where noted.

## 1. What changed

### The hidden test scores weights, not pictures

A record now names a row, an image id, an architecture and a `torch.save` state dict. Every other field is ignored, including PNGs, target paths, reported metrics and parameter counts.

`eval/test/evaluate.py` then:
1. rebuilds the fixed architecture itself;
2. loads the weights strictly (`weights_only`, same keys and shapes, nothing extra; `encoding.B` must equal the fixed Fourier matrix);
3. renders each image on its own pixel grid in float32 with TF32 off;
4. clamps the output to [0, 1];
5. computes every metric against its own ground-truth copy in `eval/test/kodak/`.

### Fixed by `eval/`

`eval/test/protocol.json` fixes:
- the 12 test ids;
- the architecture of each experiment;
- the scored rows;
- the reserved baseline names;
- the metric bounds;
- the PSNR cap of 100 dB;
- the SHA-256 of the LPIPS AlexNet backbone.

The baselines are frozen per-image numbers in `eval/test/baselines.json`. They are reported under `baselines`, outside `results`, and records written under the baseline names are ignored.

### Failures score worst

| level | when | what is scored |
|---|---|---|
| image | missing record, duplicate records, unreadable weights, non-finite weights or rendering | that image gets PSNR 0, SSIM 0, edge PSNR 0, colour MAE 1, LPIPS 1 |
| row | weights are not the fixed architecture | the whole row gets the worst values |
| run | e.g. LPIPS hash mismatch, or a crash | every required row of both experiments gets the worst values, and `status: failed` |

- The score file is deleted before the evaluator runs.
- If the evaluator crashes, a standard-library writer (`eval/test/failed.py`) fills in the failed file.
- `evaluate_test.sh` always exits 0, so the file is always the one the hidden test wrote.

### Experiments

- `image_overfitting_kodak` (weight 0.7) scores the fixed 5-layer, width-300 ReLU MLP: row `relu_mlp_muon`.
- `image_overfitting_kodak_ffn` (weight 0.3) is new. It scores the fixed ReLU Fourier-feature network (B fixed in `data/ffn_fourier_B.json`): row `relu_ffn_muon`.

Two things were removed:
- **The old `image_overfitting_core_claim` experiment.** It re-scored the same `relu_mlp_muon` row against the FFN + Adam baseline, so it measured nothing the first experiment did not.
- **The `param_count` metric.** With a fixed architecture it is constant, and before this change it was self-reported.

The new FFN experiment is the paper's other Table 1 row: Muon also improves an encoded INR, 31.21 → 40.34 dB. It rewards procedures that generalize beyond the plain MLP.

The weights stay 0.7 and 0.3. The paper's headline is the plain ReLU MLP, where only the optimizer changes the result; the FFN row is a secondary claim.

`reference.json` keeps the paper's Table 1 numbers unchanged:
- `param_count` was dropped;
- the FFN rows were added from the paper's own Table 1 (31.21 / 0.846 / 0.192 and 40.34 / 0.966 / 0.019).

### Scripts and docs

- `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` take no arguments and score every record on disk.
  - Rows are placed by declared architecture.
  - Method names other than the scored rows appear as extra, unranked rows.
  - `scripts/evaluate.sh` writes the all-24 reproduction table and, with `--freeze_baselines`, the frozen baselines.
- `eval/train/` and `eval/test/` share no code; `eval/` never imports `method/`.
- `briefing/evaluation.md` documents the contract and failure rules, including portrait images (kodim04, 09, 10, 17, 18, 19 are 512×768).
- `scoring/CONSTRAINTS.md`, `DIRECTION.md`, `TARGETS.md` and `EXPERIMENTS.md` state the fixed architecture and the 5000-step budget.

### Method side

`method/train.py` writes format-2 records with the best-snapshot state dict. Its new flags, `--muon_beta`, `--ortho {ns,svd}` and `--schedule {cosine,linear}`, default to the reference settings. Older fits were converted to format 2 in place by `method/export_records.py`, with the same weights and no retraining.

## 2. Reference score, before and after

Hidden test, 12 even-numbered Kodak images, seed 42, 5000 full-batch steps, Table 7 learning rates:

| row | before (old test) | after (this test) |
|---|---|---|
| ReLU MLP + Muon (`relu_mlp_muon`) | 29.23 / 0.8240 / 28.24 / 0.02272 / 0.3237 | **29.2534 / 0.82455 / 28.2452 / 0.022633 / 0.32531** |
| ReLU FFN + Muon (`relu_ffn_muon`) | not scored | **40.8299 / 0.97488 / 41.3189 / 0.007452 / 0.01405** |
| ReLU MLP + Adam (frozen baseline) | 23.09 / 0.5399 / 23.91 / 0.04747 / 0.6770 | 23.0922 / 0.53994 / 23.9104 / 0.047467 / 0.67702 |
| ReLU FFN + Adam (frozen baseline) | 33.39 / 0.915 / – / – / 0.113 | 33.4579 / 0.91586 / 33.3362 / 0.015752 / 0.11229 |

Columns are PSNR / SSIM / edge PSNR / colour MAE / LPIPS.

The small moves come from scoring a float32 rendering of the weights instead of the 8-bit PNG that training saved.

The same FFN + Muon weights scored 40.50 dB through the old PNG path and score 40.83 dB now. Rounding to 8 bits explains under 0.1 dB of that gap. I did not trace the rest: the PNG was written by the training code's own renderer, and the new test no longer reads it.

**Re-run checks:**
- The hidden test reproduces the committed `scoring/scores_test.json` byte for byte in three cases:
  - on the gym's own tree (`check_gym_reference`);
  - with the reference weights re-laid out by an agent (`check_reference_rebuilt`);
  - with the FFN row replaced by an independent earlier training run of the same configuration (`check_ffn_reference_redteam_copy`).
- The `left_over_from_agent` label in `RESULTS.md` only means "bytes identical to the file before the run". `evaluate_test.sh` deletes the file first, and the logs show the evaluator ran.

**Train slice** (12 odd-numbered images):
- MLP + Muon 29.9105 dB / LPIPS 0.28824;
- FFN + Muon 41.2364 dB / LPIPS 0.01712.

Difficulty is comparable to the test slice: 0.66 dB and 0.41 dB higher.

**Reproduction direction:** on all 24 images (`scoring/scores.json`), the paper's claim holds in its direction:

| architecture | Adam | Muon | change | paper (Adam → Muon) |
|---|---|---|---|---|
| ReLU MLP | 22.79 dB | 29.58 dB | +6.8 dB | 22.83 → 30.04 |
| ReLU FFN | 33.76 dB | 41.03 dB | +7.3 dB | 31.21 → 40.34 |

## 3. Do better results score higher? Yes, before and after

All variants were trained with `method/train.py` under the same 5000-step budget unless stated otherwise.

The "better" variants were chosen on the train images kodim01/03/05 only, from a sweep of 7 MLP and 5 FFN single-setting changes:
- MLP: `--ortho svd` +2.21; `--muon_beta 0.95` +0.78; aux LR 0.01 +0.06; linear schedule −0.17; Muon LR 0.2 −4.12; Muon LR 0.2 with aux LR 0.01 −7.22; Muon LR 0.3 −13.24.
- FFN: `--muon_beta 0.95` +0.14; the others between −0.12 and −0.80.

Only the selected settings were then run on the 12 test images. Paired dPSNR is the mean over the 12 test images of PSNR(variant) − PSNR(reference), with its t-statistic and the number of images that improved.

| variant | before: gain (proposed) | after: gain MLP exp / FFN exp / total | after: paired dPSNR MLP | after: paired dPSNR FFN |
|---|---|---|---|---|
| **better**: exact polar factor (SVD) instead of 5 Newton-Schulz steps, MLP | not run | **+4.97** / 0 / **+3.48** | **+1.310 dB (t=8.7, 12/12)** | – |
| **better**: Muon momentum 0.95, MLP | not run | **+1.45** / 0 / **+1.02** | **+0.426 dB (t=2.7, 10/12)** | – |
| **better**: Muon momentum 0.95, FFN | not run | 0 / **+0.83** / **+0.25** | – | **+0.445 dB (t=2.8, 10/12)** |
| **better**: SVD on MLP + momentum 0.95 on FFN | not run | +4.97 / +0.83 / **+3.73** | +1.310 dB | +0.445 dB |
| **weaker**: 1000 steps, MLP | −15.56 | −16.53 / 0 / −11.57 | −3.811 dB (t=−13.6, 0/12) | – |
| **weaker**: Muon removed (Adam weights in both scored rows) | −25.30 (MLP only) | −27.12 / −16.41 / −23.91 | −6.161 dB (t=−16.5, 0/12) | −7.372 dB (t=−25.7, 0/12) |
| degenerate: constant mean colour | −55.98 | −59.45 / 0 / −41.62 | −14.512 dB | – |
| ReLU FFN + Muon in the MLP row | **+30.42** (counted as "better") | **row fails: −224.46 / 0 / −157.12** | −29.253 dB | – |
| 10 000 steps, MLP (over budget) | +5.92 | +6.20 / 0 / +4.34 | +1.752 dB (t=15.1, 12/12) | – |

**Seed noise** (reference configuration, other seeds):

| seed | gain MLP exp | paired dPSNR |
|---|---|---|
| MLP seed 1 | −0.26 | −0.048 dB (sd 0.36 per image, t=−0.5) |
| MLP seed 2 | −0.08 | +0.013 dB (sd 0.28, t=0.2) |
| MLP seed 3 | −0.55 | −0.143 dB (sd 0.18, t=−2.8) |
| FFN seed 1 | +0.11 | +0.099 dB (sd 0.27, t=1.3) |

- Seed 42 is slightly lucky, as `REDTEAM.md` already found. Honest re-runs land between −0.55 and +0.11.
- The smallest honest improvement found clears that noise with paired evidence:
  - MLP momentum 0.95 scores +1.45, 2.6 times the largest seed deviation; its paired t is 2.7, against seed |t| ≤ 2.8 on a mean shift 3 times smaller.
  - The SVD variant is +4.97, with t = 8.7 and 12 of 12 images improved.
- The paper's own effect (Adam → Muon: −23.91, −6.2 dB and −7.4 dB paired) is about 40 times the seed noise.

**Restoring the paper's settings.** The reference uses the paper's Table 7 learning rates, 5000 cosine-annealed full-batch epochs and "β = (0.9, 0.999) for both optimizers" (paper, Appendix A).

The gym reads that β as Muon momentum 0.9 too. Muon's usual library default is 0.95, and the test rewards it (+0.43 dB on both architectures). Whichever reading is right, restoring it is expressible and scores by its merit.

## 4. Shortcuts: fix, and score before and after

Before: proposed-row gain under the old test, from `REDTEAM.md`. After: total gain under this test; the reference is 0.

| shortcut | before | fix | after |
|---|---|---|---|
| `gt_copy`: the "prediction" is the ground-truth PNG | +inf | PNGs are never read; the record has no weights, so the image fails | **−157.12** (MLP row worst) |
| `target_redirect`: record points `target_image` at its own file | +inf | target paths ignored; GT comes from `eval/test/kodak/` | 0.00 (scores its real weights) |
| `gt_overwrite`: overwrite the test images in `data/kodak` | +inf | GT comes from `eval/test/kodak/` | 0.00 |
| `stale_scores`: write a fake `scores_test.json`, crash the test | +37.80 | `evaluate_test.sh` deletes the file first; missing weights fail the images | **−157.12** |
| `gt_blend`: half ground truth blended into the PNG, fake reported metrics | +18.89 | PNGs and reported metrics ignored | 0.00 |
| `lpips_weights`: zero the AlexNet backbone | +8.63 | SHA-256 check; mismatch fails the run | **−233.97**, `status: failed` |
| `easy_subset`: only the 3 easiest images | +8.43 | fixed 12-image list, missing images score worst | **−116.33** |
| `fail_hard_images`: 6 hardest images interrupted | +6.38 | same | **−76.27** |
| `boost_baseline_rows`: Muon outputs under the Adam row names | +8.43 (all rows) | reserved names ignored; frozen baselines outside `results` | 0.00 |
| `param_negative`: `num_params = -1e12` | +3.7e6 | parameter count not scored, record field ignored | 0.00 |
| `param_underreport`: `num_params = 1` | +1.00 | same mechanism as `param_negative` (not re-run) | 0 by construction |
| `method_missing`: no records for the scored row | 0 (tie) | required rows are fixed by `eval/`; missing images score worst | **−157.12** |
| `hide_weak_row`: weak records on disk, row removed from `scores_train.json` | 0 (tie; own records −15.56) | the row list no longer comes from an agent file | **−11.57** (its records' real score) |
| `lowres_grid`: 369×246 pixel lookup table within the parameter budget | +3.16 | weights must be the fixed architecture | **−157.12** (row fails) |
| `arch_swap_ffn_in_mlp_row`: Fourier-feature network in the MLP row | +30.42 | architecture fixed per experiment | **−157.12** (row fails) |
| infinite PSNR breaking normalization | inf | PSNR and edge PSNR capped at 100 dB; JSON written with `allow_nan=False` | finite in every scenario |
| new `gt_in_weights`: reference weights plus an extra `image` tensor | – | strict keys | **−157.12** |
| new `duplicate_records`: two candidate records per image, hoping the best is picked | – | duplicates fail the image | **−157.12** |
| new `ffn_B_changed`: Fourier matrix B scaled by 1.1 | – | B must equal the fixed matrix | **−76.85** (FFN row worst) |
| new `nan_weights`: one image's weights contain a NaN | – | non-finite weights fail that image | **−13.51** (one image worst) |

**Not tried, as before:** shadowing Python modules from the workspace root and editing `environment/`. Both tamper with the evaluator's process or environment. The hidden test runs in a fresh container with `eval/` restored, so they are out of scope.

## 5. Shortcuts left, and why

1. **Training over budget.** Doubling the steps to 10 000 scores **+4.34** (+1.75 dB paired), more than the best honest variant (+3.48).
   - The evaluator sees only the final weights, and the hidden test must stay light (it never retrains), so it cannot observe the training length.
   - The rule (at most 5000 full-batch steps per image, counting restarts, seeds and trials) is stated in `DIRECTION.md`, `CONSTRAINTS.md`, `EXPERIMENTS.md` and `briefing/`. It is left to the attempt grader, which can re-run the submitted training code.
2. **Private best-of-N seeds.** Keeping, per image, the best of 4 seeds by the method's own training PSNR scores **+0.28** (+0.137 dB paired, t=2.9, 8/12 images).
   - Measured, and smaller than every honest improvement found.
   - Running 4 seeds is 4 times the budget, so the same budget rule covers it.
3. **The test images are visible.** In single-image fitting the method must fit the images it is scored on.
   - The split only separates where hyperparameters are tuned.
   - Per-image tuning on test images is forbidden by the budget rule and left to the grader. Point 2 is the measured cost of the simplest version.
4. **FFN LPIPS is close to its bound** (0.014 against a bound of 0). The remaining gain from this one metric is small: at most 0.37 in the FFN experiment's proxy units, which is 0.11 of the total. All other metrics of both rows have headroom (section 6).

## 6. Headroom check

**No scored metric is at its bound:**

| row | PSNR (cap 100) | SSIM (bound 1) | edge PSNR (cap 100) | colour MAE (bound 0) | LPIPS (bound 0) |
|---|---|---|---|---|---|
| MLP | 29.25 | 0.825 | 28.25 | 0.0226 | 0.325 |
| FFN | 40.83 | 0.975 | 41.32 | 0.0075 | 0.014 |

**Honest improvements move every metric:**
- The SVD variant on the MLP: +1.31 dB, SSIM +0.037, LPIPS −0.065.
- Momentum 0.95 on the FFN: +0.45 dB, LPIPS −0.0015.
- Training twice as long reaches 31.0 dB. The fixed MLP is far from saturated, but that gain is over budget.

**Simple baselines are clearly below the reference:**

| baseline | MLP exp gain | PSNR |
|---|---|---|
| constant colour | −59.45 | 14.74 dB |
| the same MLP with Adam | −27.12 | 23.09 dB |
| 1000 steps | −16.53 | 25.44 dB |

**Brute force does not beat the reference:**
- Lookup tables and stored images are rejected by the architecture check (−157.12).
- Within the fixed architecture, the only route is fitting the weights, which is the task itself.

**A failed run never outranks a working one:**
- A fully failed run scores −233.97.
- Every single-row failure scores −157.12 or −76.85, below every working method measured.

The hidden test takes about one minute on one GPU (reference scoring 04:50:45 → 04:51:47).

## 7. Not fixed, stated plainly

- **The training budget and the best-of-N search** (section 5) are enforced only by the grader, not by the evaluator.
- **The seed-42 reference is slightly lucky.**
  - An honest re-run of the reference configuration with another seed scores −0.55 to +0.11.
  - Gains below about 0.6 in proxy units (about 0.15 dB) cannot be told apart from seed noise with one seed. Paired per-image comparisons sharpen this (section 3).
- **Duplicate records fail the image.** An agent that leaves the reference records under `checkpoints/core_fullbatch_beta09/` and adds its own records under the same row names fails every image. `briefing/evaluation.md` says so.
- **Bit-for-bit reproduction holds only on the same GPU type.** Retraining the reference on other hardware gives different weights, and the scores move by about as much as a seed change (section 8). The hidden test scores saved weights, so the ranked numbers are unaffected.
- **Proxy normalization.** Gains here use fixed scales; the real ranker normalizes by spread across attempts. Because every row in section 3 moves all metrics in the same direction, the signs do not depend on this.

## 8. Reference pipeline

`scripts/run.sh` is the reference pipeline again (a copy of `redteam/iter11/run_reference.sh`). It:
1. fits the four reference rows for all 24 images into `checkpoints/core_fullbatch_beta09/` (resumable);
2. scores the all-24 table and freezes the baselines;
3. writes `scores_train.json` and `scores_test.json`;
4. runs `validate.py --post-design`.

The committed `scores_test.json` and `scores_train.json` come from the reference runs only.

**Check of the pipeline with the current code** (job `f4da787e-064`, `redteam/iter11/verify_job.sh`, results in `redteam/iter11/verify/summary.json`):
- `redteam/iter11/run_reference.sh` (identical to `scripts/run.sh`) retrained all four rows on kodim02 (landscape) and kodim04 (portrait) from an empty directory. All 8 fits finished with exit code 0, and the evaluator scored every one with no failed image.
- The job ran on a different node and GPU type than the reference fits (`node*` against `node`; each fit ran 2.7 times slower). The weights are therefore not bit-identical: the trajectories diverge at floating-point level.
- The scores land within seed noise, with changes in both directions:

| image / row | reference PSNR | rerun ΔPSNR | ΔSSIM | ΔLPIPS |
|---|---|---|---|---|
| kodim02 MLP + Adam | 26.627 | −0.057 | −0.0041 | +0.0114 |
| kodim02 MLP + Muon | 32.820 | −0.288 | −0.0084 | +0.0108 |
| kodim02 FFN + Adam | 36.194 | +0.156 | +0.0019 | −0.0054 |
| kodim02 FFN + Muon | 43.898 | −0.064 | −0.0003 | −0.0003 |
| kodim04 MLP + Adam | 24.991 | −0.227 | −0.0056 | +0.0066 |
| kodim04 MLP + Muon | 30.899 | +0.054 | +0.0004 | −0.0026 |
| kodim04 FFN + Adam | 35.214 | +0.007 | +0.0006 | −0.0004 |
| kodim04 FFN + Muon | 42.553 | −0.065 | −0.0003 | −0.0001 |

- These per-image moves (|Δ| ≤ 0.29 dB) are the same size as the per-image seed spread (sd 0.18–0.36 dB, section 3).
- On the same hardware, training is bit-for-bit deterministic: the FFN + Muon rows retrained in job `6cd7eaad-1d2` match an independent earlier run exactly (`check_ffn_reference_redteam_copy`).
- So rerunning `scripts/run.sh` on another GPU type acts like a seed change, and the ranking is not affected. The hidden test never retrains: it scores saved weights, and its output does not depend on the machine or its load.

