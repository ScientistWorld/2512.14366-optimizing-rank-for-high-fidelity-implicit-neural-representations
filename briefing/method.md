# Paper's Method

## Key Contribution

The paper proposes that **vanilla ReLU MLPs can represent high-frequency signals when trained with orthogonalizing optimizers**, specifically Muon. The core insight is that the inability of standard MLPs to fit high-frequency content is not an architectural limitation but a symptom of **stable rank degradation during training**. Muon preserves high stable rank through near-orthogonal weight updates, enabling ReLU MLPs to match the quality of Fourier Feature Networks trained with Adam.

## Approach

### Stable Rank Perspective
The paper analyzes INR training through the lens of **stable rank** of network weight matrices:

```
s(A) = ||A||_F² / ||A||_2² = Σᵢ σᵢ² / σ_max²
```

The stable rank measures how distributed the energy of a matrix is among its singular values. Key observations:
1. **Input coordinates** (e.g., 2D coordinates for images) have rank ≤ 2, constraining first-layer weight updates
2. Through successive layers, activation rank can only decrease or stay the same
3. Standard optimizers (SGD, Adam) produce **low-rank gradient updates**, accelerating this degradation
4. **Orthogonalizing optimizers** produce **high-rank updates**, counteracting rank collapse

### Muon Optimizer
Muon is an orthogonalizing optimizer that applies the Newton-Schulz iteration to orthonormalize gradient updates:

1. For each weight matrix W with gradient G:
2. Compute the orthogonalized update: `Ortho(G) = P Q^T` where `G = P Σ Q^T` is the SVD
3. Apply the update scaled by learning rate: `W ← W - lr * Ortho(G)`

The Newton-Schulz iteration approximates SVD-based orthogonalization efficiently:
```
Y_k = (3/2) Y_{k-1} - (1/2) Y_{k-1} @ (Y_{k-1}^T @ Y_{k-1})
```
Starting from Y_0 = G / ||G||_F, after ~5 iterations this converges to the orthogonal matrix closest to G.

### Hybrid Optimization Strategy
Following Jordan et al. (2024):
- **Hidden-layer weight matrices**: Muon optimizer
- **Input/output embeddings, biases, and non-hidden parameters**: Adam optimizer

This hybrid approach lets Muon's rank-preserving updates benefit the core weight matrices while Adam handles auxiliary parameters.

### Compatibility with INR Architectures
Muon is architecture-agnostic and composes with all existing INR architectures:
- ReLU MLP (major gains: ~7-8 dB PSNR improvement)
- ReLU FFN (Fourier Feature Networks)
- Gaussian MLP/FFN
- SIREN (sinusoidal activations)
- WIRE (wavelet activations)
- FINER (frequency-tuned activations)

## Main Claims

### Primary Claim
Using Muon optimizer instead of Adam for INR training substantially improves reconstruction fidelity across all architectures and modalities, via orthogonalized weight updates that preserve stable rank.

### Secondary Claims
1. Muon closes the performance gap between vanilla ReLU MLPs and Fourier Feature Networks (ReLU MLP + Muon ≈ ReLU FFN + Adam)
2. Muon benefits all architectures, with largest relative improvements on ReLU-based INRs
3. The stable rank perspective unifies previous architectural interventions (Fourier Features, SIREN, BatchNorm) as rank-increasing techniques
4. Muon works across diverse domains: images, audio, 3D shapes, CT reconstruction, super-resolution, NeRF
5. Muon also improves perceptual quality (LPIPS) in addition to pixel-level metrics (PSNR, SSIM)
