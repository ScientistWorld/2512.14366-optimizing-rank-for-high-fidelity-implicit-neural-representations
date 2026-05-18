# Scientist Constraints

## Model
The scientist must use the same INR architectures described in the paper:
- ReLU MLP: 5-layer MLP, 300 hidden dimensions, no positional encoding
- ReLU FFN: 4-layer MLP with Fourier Feature encoding (σ=10, 256 frequencies), 256 hidden dimensions
- Gaussian MLP: 5-layer MLP with Gaussian activation (scale=30), 300 hidden dimensions
- SIREN: 5-layer MLP with sinusoidal activation (ω₀=40, ω_hidden=40), 300 hidden dimensions
- WIRE: 5-layer MLP with WIRE activation (σ=10, ω=20), 300 hidden dimensions
- FINER: 5-layer MLP with variable-periodic activation (ω₀=40, ω_hidden=40), 300 hidden dimensions

No architectural modifications are allowed. The scientist may ONLY modify the optimizer. The core contribution is showing that optimizer choice (Muon vs Adam) matters for INR quality.

## Data
For image overfitting: Kodak dataset (24 images, 768×512). No external images allowed. The scientist may only evaluate on the provided images.

For audio overfitting: Bach Cello Suite audio clip. The scientist may use the provided audio or generate synthetic audio signals for testing.

## Training Procedure
- Training must use coordinate-based overfitting (train on single images independently)
- Coordinates must be normalized to [-1, 1] range
- Learning rate scheduling: cosine annealing with minimum LR = 10⁻⁶
- Epochs: 5000 for image/audio experiments
- Batch size: full-batch image fitting for the primary Kodak experiment unless a run fails from memory limits
- Hyperparameter selection: select best LR on first image (kodim01.png), then apply to all

## Compliance Checklist
- [ ] Model architecture matches paper specification (layer counts, hidden dims, activation types)
- [ ] Hyperparameters match paper specification (LR sweep ranges, σ values, ω values)
- [ ] Only the optimizer is modified (not architecture, loss function, or data)
- [ ] Evaluation uses Kodak dataset only (24 images)
- [ ] Aggregate reports average across the declared Kodak split rather than a single cherry-picked image
