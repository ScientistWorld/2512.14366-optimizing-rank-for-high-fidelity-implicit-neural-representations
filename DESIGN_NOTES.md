# Train/Test Evaluation Design Notes

## Checked

- Confirmed `scripts/evaluate_train.sh` invokes `eval.train.evaluate` and defaults to `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval.test.evaluate`, defaults to `scoring/scores_test.json`, and carries a held-out test path rather than a train copy-paste.
- Confirmed both slices enumerate `*_record.json` artifacts from the checkpoint directory instead of hardcoding a method name.
- Confirmed both evaluators consume method-emitted prediction records and images; they do not import from `method/` or regenerate the training procedure inline.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Confirmed shell syntax with `bash -n` for both evaluate scripts.

## Changed

- Added `edge_psnr` to both train and test evaluators. This scores Sobel-edge reconstruction fidelity from the emitted prediction image and target, making smooth PSNR-oriented shortcuts easier to detect.
- Added `color_mae` to both train and test evaluators. This penalizes color-shifted reconstructions that can look acceptable under some aggregate metrics.
- Added a top-level `slice` marker to train/test score outputs so accidental train/test artifact reuse is easier to spot.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Added `edge_psnr` and `color_mae` to both existing experiments in `scoring/reference.json`, without changing paper-reported result entries.

## Runtime Concerns For Runner Iteration

- LPIPS still requires the `lpips` package and local weights to be available. The scripts intentionally do not pass `--no_lpips`; if dependency setup fails, fix setup rather than falling back to record-reported LPIPS.
- The split is still a Kodak odd/even image split. It is balanced and lightweight, but only 12 images per slice; runner iteration should watch for high variance if a method has incomplete records.
- The test evaluator can optionally require method keys from `scoring/scores_train.json`. If the runner invokes test before train, it will still score discovered test records, but it cannot enforce exact train/test method-key parity.
- Existing paper-reference result rows do not contain the newly added derived metrics because they are historical reported values, not recomputed artifacts. Future train/test score files should contain the new metrics.
