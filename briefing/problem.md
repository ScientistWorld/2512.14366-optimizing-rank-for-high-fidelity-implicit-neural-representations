# Problem Definition

## Task

Fit a coordinate-based neural representation to an image: a fixed neural network maps each pixel coordinate (x, y) in [-1, 1]² to its RGB value, and its weights are learned so that rendering the network on the image's pixel grid (768×512 landscape or 512×768 portrait) reproduces the image. Each Kodak image is an independent fitting problem. The method sees only the image it is fitting.

The networks are fixed. What a method controls is **how the weights are obtained**: the training procedure, including update rule, initialization, schedule, loss and step selection. Two architectures are used:

| architecture | definition | parameters |
|---|---|---|
| `relu_mlp` | 5 linear layers 2 → 300 → 300 → 300 → 300 → 3, ReLU between layers, raw (x, y) input | 272,703 |
| `relu_ffn` | fixed Fourier features [cos(2π·xB), sin(2π·xB)] with the fixed matrix B in `data/ffn_fourier_B.json` (2 × 256, σ = 10), then 4 linear layers 512 → 256 → 256 → 256 → 3 with ReLU between | 264,195 |

Each image has a fixed budget of **5000 full-batch optimization steps**: 5000 gradient evaluations over all 393,216 pixels, or the same number of pixel visits in minibatches. The budget covers everything done on that image, including restarts, seeds, line searches and hyperparameter trials.

## Why It Matters

Coordinate networks represent images, audio, shapes, medical scans and scenes as continuous functions. A plain ReLU MLP on raw coordinates is the simplest and smoothest such model, and it is widely believed to be unable to reproduce fine detail. Encodings and special activations are the usual fix. Whether a better training procedure alone can recover that detail, at a fixed architecture and a fixed compute budget, is the open question here.

## Success Criteria

A successful method:
- reconstructs every image more faithfully (PSNR, SSIM, Sobel-edge fidelity, colour error);
- improves perceptual quality (LPIPS), not only average pixel error;
- works across all images, not on a selected subset;
- helps both architectures, since a procedure that only helps one is less general;
- stays within the fixed architectures and the per-image step budget.

## Key Challenges

1. **High-frequency detail:** with standard training, a ReLU MLP on raw coordinates produces blurry reconstructions.
2. **Fixed budget:** gains have to come from using the 5000 steps better, not from more steps.
3. **Perceptual quality:** small pixel errors can still look wrong.
4. **Generality:** the same procedure should help an encoded architecture as well.
