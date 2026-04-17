# Evaluation

## Metrics

All metrics are computed between the ground truth signal and the INR reconstruction.

### Image Representation
- **PSNR** (Peak Signal-to-Noise Ratio, dB): Higher is better. Measures pixel-level reconstruction quality.
- **SSIM** (Structural Similarity Index): Higher is better (0-1 scale). Measures structural fidelity.
- **LPIPS** (Learned Perceptual Image Patch Similarity): Lower is better (0-1 scale). Measures perceptual similarity using a pretrained AlexNet network, matching the paper's released image-fitting code.

### Audio Representation
- **SNR** (Signal-to-Noise Ratio, dB): Higher is better. Measures reconstruction quality in the signal domain.
- **SI-SNR** (Scale-Invariant SNR, dB): Higher is better. SNR variant that removes scale dependency.

### 3D Shape Representation (SDFs)
- **Chamfer Distance** (CD × 10⁴): Lower is better. Measures point-wise distance between predicted and ground truth SDF surfaces.
- **IoU** (Intersection over Union): Higher is better. Volumetric overlap between predicted and ground truth shapes.

### CT Reconstruction & Super-Resolution (Inverse Problems)
- Same metrics as image representation: PSNR, SSIM, LPIPS.

### NeRF (Novel View Synthesis)
- Same metrics as image representation: PSNR, SSIM, LPIPS.

## Baselines and Targets

### Image Overfitting (Kodak Dataset, 24 images at 768×512)
| Model | Adam PSNR | Muon PSNR | Adam LPIPS | Muon LPIPS |
|-------|-----------|-----------|------------|------------|
| ReLU MLP | 22.83 | 30.04 | 0.653 | 0.290 |
| ReLU FFN | 31.21 | 40.34 | 0.192 | 0.019 |
| Gaussian MLP | 35.28 | 40.81 | 0.059 | 0.013 |
| SIREN | 39.33 | 41.43 | 0.019 | 0.011 |
| WIRE | 32.43 | 42.99 | 0.224 | 0.007 |
| FINER | 39.87 | 42.59 | 0.013 | 0.005 |

The most notable result: **Muon enables a vanilla ReLU MLP to reach ~30 dB PSNR, matching ReLU FFN with Adam** (~31 dB).

### Audio Overfitting (Bach Cello Suite, 6-second clip)
| Model | Adam SNR | Muon SNR | Adam SI-SNR | Muon SI-SNR |
|-------|----------|----------|-------------|-------------|
| ReLU FFN | 8.23 | 19.71 | 7.58 | 19.67 |
| Gaussian FFN | 38.73 | 43.99 | 38.73 | 43.99 |
| SIREN | 38.37 | 47.85 | 38.37 | 47.85 |
| FINER | 26.48 | 36.11 | 26.47 | 36.11 |

## Evaluation Protocol

### Image Overfitting (Primary Benchmark)
1. Use the Kodak dataset (24 images, 768×512 resolution)
2. Train INR on each image independently from scratch
3. Normalize coordinates to [−1, 1]
4. Training: 5000 epochs with cosine annealing LR schedule (min LR = 10⁻⁶)
5. Log metrics every 500 epochs, report final metrics
6. Select best hyperparameters via LPIPS on first image, then apply to all
7. Report mean ± std across all 24 images

### Architecture Specifications (Image Overfitting)
- **ReLU MLP**: 5-layer MLP (input→hidden→hidden→hidden→output), 300 hidden dimensions
- **ReLU FFN**: 4-layer MLP with Fourier Feature encoding (σ=10), 256 hidden dimensions
- **Gaussian MLP**: 5-layer MLP with Gaussian activation (scale=30), 300 hidden dims
- **Gaussian FFN**: 4-layer MLP with Fourier Features + Gaussian activation
- **SIREN**: 5-layer MLP with sin activation (ω₀=40, ω_hidden=40)
- **WIRE**: 5-layer MLP with WIRE activation (σ=10, ω=20)
- **FINER**: 5-layer MLP with variable-periodic activations

### Audio Overfitting
1. Normalize coordinates to [−100, 100] for SIREN/FINER, [−1, 1] for others
2. Train for 5000 epochs with cosine annealing
3. Report SNR and SI-SNR

### SDF Overfitting
1. Stanford 3D Scanning Repository shapes (Armadillo, Thai Statue)
2. 8 hidden layers, 32 hidden dimensions
3. 200,000 iterations with exponential LR decay
4. Report Chamfer Distance and IoU

### Inverse Problems (CT, SISR, NeRF)
- Follow domain-specific protocols as detailed in the paper
- CT: 100-projection sparse-view reconstruction
- SISR: 4× upsampling on DIV2K image 0001.png
- NeRF: 25-image sparse-view training on synthetic scenes
