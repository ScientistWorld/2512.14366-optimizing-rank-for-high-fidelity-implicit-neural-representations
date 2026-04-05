# Overview

- **Paper ID:** 2512.14366
- **Title:** Optimizing Rank for High-Fidelity Implicit Neural Representations
- **Domain:** Computer Vision / Implicit Neural Representations
- **TL;DR:** Using the Muon orthogonalizing optimizer instead of Adam preserves stable rank in INR training, enabling even vanilla ReLU MLPs to capture high-frequency signals with quality comparable to Fourier Feature Networks.

## Short Summary

Implicit Neural Representations (INRs) parameterize signals as continuous functions via MLPs. Standard ReLU MLPs struggle to represent high-frequency details due to spectral bias. This paper shows the root cause is not architectural — it's *rank degradation during training* with standard optimizers like Adam. The proposed solution is the Muon optimizer, which applies near-orthogonal weight updates via Newton-Schulz iteration, preserving stable rank throughout training. On the Kodak image dataset, Muon improves ReLU MLP PSNR by ~7 dB over Adam, bringing it to parity with Fourier Feature Networks trained with Adam. The approach generalizes across all INR architectures and modalities including audio, 3D shapes, CT reconstruction, and NeRF.

## Key Results

- **Image Overfitting (Kodak)**: ReLU MLP + Muon achieves 30.04 dB PSNR vs 22.83 dB with Adam — a 7.2 dB improvement that matches ReLU FFN + Adam
- **Audio Overfitting (Bach)**: ReLU FFN + Muon achieves 19.71 dB SNR vs 8.23 dB with Adam — an 11.5 dB improvement
- **Inverse Problems**: Muon consistently improves CT reconstruction, super-resolution, and NeRF across all architectures
- **Architecture Agnostic**: Muon benefits all INR architectures (ReLU MLP, ReLU FFN, Gaussian MLP, SIREN, WIRE, FINER), with largest gains on ReLU-based INRs
