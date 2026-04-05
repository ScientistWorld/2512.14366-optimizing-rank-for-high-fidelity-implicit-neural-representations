# Evaluation Targets

## Primary: image_overfitting_kodak
Image overfitting on Kodak dataset (24 images, 768×512). Train INR on each image from scratch for 5000 epochs with cosine annealing. Report mean ± std across all 24 images.

- **Metric**: PSNR (dB, higher is better) — primary
- **Metric**: SSIM (higher is better) — secondary
- **Metric**: LPIPS (lower is better) — perceptual quality

## Primary: image_overfitting_core_claim
The core claim: Muon enables vanilla ReLU MLP to match ReLU FFN with Adam. Target: ReLU MLP + Muon ≈ 30 dB PSNR (comparable to ReLU FFN + Adam at 31.21 dB).

- **Metric**: PSNR (dB, higher is better)
- **Metric**: LPIPS (lower is better)

## Primary: audio_overfitting_bach
Audio overfitting on Bach Cello Suite (6-second clip). Train INR on 1D audio signal.

- **Metric**: SNR (dB, higher is better)
- **Metric**: SI-SNR (dB, higher is better)

## Constraint: parameter_efficiency
The method should not increase parameter count. Muon is an optimizer replacement, not an architecture change.

- **Metric**: Model parameter count must match the baseline architecture

## Ablation: optimizer_comparison
The key ablation: same architecture (ReLU MLP) with Muon vs Adam should show significant PSNR improvement (~7 dB).

- **Metric**: PSNR gap (Muon - Adam) should be positive and substantial
