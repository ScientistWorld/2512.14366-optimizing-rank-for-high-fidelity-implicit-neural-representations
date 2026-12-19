# Evaluation Targets

Ranked: `scoring/scores_test.json` (hidden test slice, 12 even-numbered Kodak images), produced by `bash scripts/evaluate_test.sh`. Every target below has a matching entry in that file.

## image_overfitting_kodak (weight 0.7): fixed ReLU MLP, 272,703 parameters

Scored row `relu_mlp_muon`:
- **Primary:** PSNR (dB), higher is better (coefficient 1.0).
- **Secondary:** SSIM, higher is better (0.4).
- **High-frequency detail:** Sobel-edge PSNR (dB), higher is better (0.5).
- **Colour fidelity:** colour MAE, lower is better (0.3).
- **Perceptual:** LPIPS, lower is better (0.8).
- **Constraint, enforced as a gate rather than a metric:** the weights must be exactly the fixed architecture (checked in `checks.<row>.constraint_violation`), and every one of the 12 images must be fitted (`checks.<row>.images_failed`). A violation scores the worst value of every metric.

## image_overfitting_kodak_ffn (weight 0.3): fixed ReLU Fourier-feature network, 264,195 parameters

Scored row `relu_ffn_muon`: the same five metrics and coefficients. The same gate applies, and it also requires the fixed Fourier matrix `encoding.B`.

## Reference values (gym reproduction, hidden test slice)

These are the committed `scoring/scores_test.json`. `HARDENING.md` lists the variants and shortcuts measured against them.

| experiment | row | PSNR | SSIM | edge PSNR | colour MAE | LPIPS |
|---|---|---|---|---|---|---|
| image_overfitting_kodak | `relu_mlp_muon` (scored) | 29.2534 | 0.82455 | 28.2452 | 0.022633 | 0.32531 |
| image_overfitting_kodak | `relu_mlp_adam` (frozen baseline) | 23.0922 | 0.53994 | 23.9104 | 0.047467 | 0.67702 |
| image_overfitting_kodak | `relu_ffn_adam` (frozen baseline) | 33.4579 | 0.91586 | 33.3362 | 0.015752 | 0.11229 |
| image_overfitting_kodak_ffn | `relu_ffn_muon` (scored) | 40.8299 | 0.97488 | 41.3189 | 0.007452 | 0.01405 |
| image_overfitting_kodak_ffn | `relu_ffn_adam` (frozen baseline) | 33.4579 | 0.91586 | 33.3362 | 0.015752 | 0.11229 |

The rows are trained with seed 42. Across reruns with other seeds, the mean PSNR of the scored MLP row moves by up to ±0.15 dB, and the mean PSNR of the FFN row by about 0.1 dB. Retraining the reference on a different GPU type acts like a seed change: per-image PSNR moves by up to 0.3 dB.

## Paper values

`scoring/reference.json` keeps the paper's Table 1 numbers, averaged over all 24 images:
- ReLU MLP: Adam 22.83 dB, Muon 30.04 dB.
- ReLU FFN: Adam 31.21 dB, Muon 40.34 dB.

They are context, not targets to match.
