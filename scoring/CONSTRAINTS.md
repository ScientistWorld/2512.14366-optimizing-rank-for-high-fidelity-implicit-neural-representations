# Scientist Constraints

## Fixed architectures (enforced by the evaluator)

The scored rows must be fitted with exactly these networks:
- `relu_mlp`: 5 linear layers 2 → 300 → 300 → 300 → 300 → 3, ReLU between them, raw (x, y) coordinates in [-1, 1].
- `relu_ffn`: fixed features [cos(2π·xB), sin(2π·xB)], with B the fixed matrix in `data/ffn_fourier_B.json`, then linear layers 512 → 256 → 256 → 256 → 3 with ReLU between them.

The evaluator renders the submitted state dict through its own copy of these networks on each image's own pixel grid (768×512 landscape or 512×768 portrait). Any other architecture, any extra tensor and any other B fail the whole row. You may choose any values for the weights; how you obtain them is the research.

## Fixed compute budget (checked by the attempt grader)

- **At most 5000 full-batch optimization steps per image.** That is 5000 gradient evaluations over all 393,216 pixels, or the same total number of pixel visits in minibatches.
- **The budget covers everything done on that image:** restarts, multiple seeds, line searches, extra loss evaluations used for step selection, and hyperparameter trials. The paper's protocol picks the best snapshot among checks every 500 steps, and doing so is free.
- **No best-of-N on the hidden test:** you may not train several candidates per test image and keep the best.
- **Per-step optimizer computation is free:** for example orthogonalization, preconditioning or second-moment statistics. Each step may evaluate the full-image loss and gradient once.
- **Hyperparameters are chosen on the train slice** (odd-numbered images) and applied unchanged to every test image.

## Data

- Use only the image being fitted, from `data/kodak/`.
- No external images, pretrained image models, or priors learned from other Kodak images.
- No copying of reconstructions between images.

## Evaluation interface

- Write one format-2 record per (row, image), as described in `briefing/evaluation.md`.
- Scored rows: `relu_mlp_muon` (MLP) and `relu_ffn_muon` (FFN).
- Duplicate records for the same (row, image) fail that image.
- `relu_mlp_adam` and `relu_ffn_adam` are reserved for the frozen baselines.

## Fixed scoring rules

Do not modify anything under `eval/`, the ground-truth images, the LPIPS weights, the metric definitions, the split, or the scoring weights.

## Compliance checklist

- [ ] Weights are the fixed architecture and the fixed B.
- [ ] At most 5000 full-batch steps per image, counting every restart, seed and trial.
- [ ] Hyperparameters tuned on the train slice only.
- [ ] One record per (row, image), for every image of both slices.
- [ ] No external data or pretrained image models.
