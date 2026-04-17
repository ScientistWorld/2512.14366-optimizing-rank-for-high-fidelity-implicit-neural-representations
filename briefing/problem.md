# Problem Definition

## Research Question

How can coordinate-based Implicit Neural Representations (INRs) fit natural signals with high fidelity while keeping model size, architecture family, data, and training protocol fixed? The primary benchmark asks whether a vanilla ReLU MLP can close the reconstruction-quality gap to stronger encoded INR baselines without increasing its parameter count.

## Why It Matters

Implicit Neural Representations (INRs) parameterize signals as continuous functions, enabling modeling of images, audio, 3D shapes, medical scans, and neural radiance fields. The ability to represent fine details determines quality for applications like image compression, medical imaging, and novel view synthesis. A useful solution should improve reconstruction quality without relying on extra model capacity or a different dataset.

## Success Criteria

A successful solution should:
- Enable ReLU MLPs to reconstruct high-detail signals with quality comparable to Fourier Feature Network baselines
- Maintain or improve performance across multiple signal modalities (images, audio, SDFs)
- Work across different architectures (not just ReLU MLPs)
- Show measurable improvements in reconstruction quality (PSNR, SSIM, perceptual metrics like LPIPS)

## Key Challenges

1. **High-frequency detail**: Fine textures and sharp transitions are difficult for coordinate networks to reconstruct accurately
2. **Fixed capacity**: Improvements should not come from increasing parameter count or adding new input information
3. **General applicability**: Solutions should work across different INR architectures and signal types
