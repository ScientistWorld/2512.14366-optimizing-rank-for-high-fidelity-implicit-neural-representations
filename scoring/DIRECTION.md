# Research Direction

## Research Problem

Under a fixed architecture and a fixed budget of 5000 full-batch steps per image, how should a coordinate network be trained so that it reproduces natural images with as much fine detail as possible? The gym rewards training procedures that extract more from the same model and the same compute.

## In Scope

- Update rules and optimizers (first-order, preconditioned, normalized or orthogonalized updates, per-layer treatment).
- Learning-rate and momentum schedules.
- Initialization of the fixed networks, including the first-layer partition for raw coordinates.
- Losses and reweighting of pixels during training.
- Minibatching and pixel sampling within the budget.
- Snapshot selection within the run.
- Any combination of the above, as long as it is the same procedure for every image of a slice, with hyperparameters set on the train slice.

## Out of Bounds

- Changing the architecture: width, depth, activations, encodings, the Fourier matrix B, extra tensors. The evaluator rejects it.
- Exceeding 5000 full-batch steps per image, for example through longer training, restarts, best-of-N seeds or per-image hyperparameter search on test images.
- External images, pretrained image models, or copying reconstructions between images.
- Editing `eval/`, the ground truth, the LPIPS weights, the split or the scoring weights.

## Optimization Goal

On both architectures, a better procedure should:
- raise PSNR, SSIM and edge PSNR;
- lower LPIPS and colour error.

Gains on the plain ReLU MLP count most (weight 0.7). Gains that carry over to the Fourier-feature network count as well (weight 0.3).
