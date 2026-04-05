# Research Direction

## Research Problem
This paper improves Implicit Neural Representation (INR) quality through optimization strategy. The core question is whether orthogonalizing weight updates during training can preserve network expressiveness (stable rank) and thus enable better reconstruction of high-frequency signals. The paper demonstrates that Muon, an orthogonalizing optimizer, consistently outperforms Adam across all INR architectures and modalities.

## Core Contribution
The paper's novelty is the insight that standard optimizers cause rank degradation in INR weight matrices during training, which manifests as spectral bias (inability to capture high-frequency content). The Muon optimizer counteracts this by applying near-orthogonal weight updates via Newton-Schulz iteration, preserving stable rank throughout training.

The scientist must work on improving the optimizer-level contribution for INRs. This means:
- Exploring different orthogonalizing optimizer variants
- Improving the Newton-Schulz iteration (convergence speed, numerical stability)
- Combining Muon with other optimization techniques (scheduling, warmup)
- Investigating adaptive learning rates for orthogonalized updates

## Approach Scope
The scientist should focus on the optimizer component of INR training. They may:
- Modify the Muon optimizer (learning rates, momentum, iteration count)
- Design new orthogonalizing optimizers
- Combine Muon with adaptive gradient techniques
- Explore different orthogonalization methods (SVD-based, QR-based)
- Investigate per-layer vs per-network orthogonalization strategies

## Out of Bounds
- Switching to a fundamentally different architecture (Transformer-based INRs, diffusion-based methods)
- Adding architectural modifications (attention layers, skip connections, coordinate encodings beyond Fourier Features)
- Using different loss functions (perceptual losses, adversarial losses)
- Using external pretrained models or features
- Training on datasets beyond what the paper uses (ImageNet, COCO, etc.)
- Modifying the coordinate normalization or representation scheme
- Changing the INR paradigm itself (e.g., switching to hash encoding)
