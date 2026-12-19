# Evaluation

## Slices

The 24 Kodak images (768×512 landscape, or 512×768 portrait for kodim04, 09, 10, 17, 18 and 19) are split into two fixed slices of 12 images:

- **train**: odd-numbered images (kodim01, 03, …, 23). They are visible, and all tuning is done here. `scripts/evaluate_train.sh` writes `scoring/scores_train.json`.
- **test**: even-numbered images (kodim02, 04, …, 24). This is the hidden test. `scripts/evaluate_test.sh` writes `scoring/scores_test.json`, and only this file is ranked.

In single-image fitting, the method must fit every image it is scored on, so the test images themselves are visible in `data/kodak/`. The method still has to fit them under the same budget, using settings chosen on the train slice. The evaluator keeps its own copy of the ground truth, so editing `data/` changes nothing in scoring.

## What a method submits: weights, not pictures

For every (row, image) the method writes one record, `<anything>/<method_name>_record.json`, somewhere under `checkpoints/`:

```json
{
  "method_name": "relu_mlp_muon",
  "image_id": "kodim02",
  "architecture": "relu_mlp",
  "weights": "checkpoints/my_run/kodim02/relu_mlp_muon_weights.pt"
}
```

`weights` is a file written with `torch.save(model.state_dict())`. A dict with key `model_state` is also accepted. The state-dict keys must be exactly those of the fixed architecture:
- `relu_mlp`: `net.{0,2,4,6,8}.{weight,bias}`
- `relu_ffn`: `encoding.B` plus `net.{0,2,4,6}.{weight,bias}`

`encoding.B` must equal `data/ffn_fourier_B.json`. Every other record field is ignored, including PNGs, paths to targets, reported metrics and parameter counts.

The evaluator rebuilds the architecture itself and loads the weights strictly (`weights_only`). It renders the image on that image's own pixel grid in float32: x = linspace(-1, 1, W) along the width, y = linspace(-1, 1, H) along the height (W×H = 768×512 for landscape images, 512×768 for portrait ones), input order (x, y). The output is clamped to [0, 1], and every metric is computed from that rendering.

## Scored rows

| experiment | weight | architecture | scored row |
|---|---|---|---|
| `image_overfitting_kodak` | 0.7 | `relu_mlp` | `relu_mlp_muon` |
| `image_overfitting_kodak_ffn` | 0.3 | `relu_ffn` | `relu_ffn_muon` |

Write your method's records under these two row names, with exactly one record per (row, image). `scripts/run.sh` writes the gym's own reference records for both rows under `checkpoints/core_fullbatch_beta09/`. Replace them, or move them out of `checkpoints/`, before you write your own records under the same names. Otherwise every image has two records and fails. Other method names found on disk are scored too and appear as extra rows, but the ranking compares the scored rows. The row names `relu_mlp_adam` and `relu_ffn_adam` are reserved for the frozen baselines. Records with those names are ignored, and the baseline numbers come from `eval/<slice>/baselines.json`. They appear under each experiment's `baselines` key as context, outside `results`.

## Metrics

Each metric is computed per image and averaged over the slice's fixed 12 images:

| metric | better | failed-image value |
|---|---|---|
| PSNR (dB, capped at 100) | higher | 0 |
| SSIM (11×11 window) | higher | 0 |
| edge PSNR (Sobel responses, dB) | higher | 0 |
| colour MAE | lower | 1 |
| LPIPS (AlexNet, pinned weights) | lower | 1 |

Metric values are clamped to these bounds.

## Failure rules

- **Image-level failure.** An image gets the failed values in every metric when its record is missing, when there is more than one record for the same (row, image), when its weights file is missing or unreadable, or when the weights or the rendering are not finite.
- **Row-level failure.** If any record of a row holds weights that are not the fixed architecture (different keys or shapes, extra tensors, a different B), the whole row fails. Every image gets the failed values, and the reason is recorded under `checks`.
- **Run-level failure.** If the run cannot be scored at all (for example the LPIPS backbone in `data/downloads/torch` does not match its pinned SHA-256), every scored row gets the failed values and `status` is `failed`.
- **Leftover score files.** The score file is deleted before evaluation and always rewritten, so a file left over from earlier is never used.

Each experiment in the score file also reports, outside `results` and unranked:
- `checks`: architecture, parameter count, failed images, constraint violations;
- `per_image`: the values per image;
- `baselines`: the frozen baseline means.

## Reproduction table

`scripts/evaluate.sh` scores every method on disk, baselines included, on all 24 images into `scoring/scores.json`. It reproduces the paper's Table 1 rows and is not ranked.
