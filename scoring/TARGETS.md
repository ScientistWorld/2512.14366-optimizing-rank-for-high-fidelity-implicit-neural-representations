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

## Paper values

`scoring/reference.json` keeps the paper's Table 1 numbers, averaged over all 24 images:
- ReLU MLP: Adam 22.83 dB, Muon 30.04 dB.
- ReLU FFN: Adam 31.21 dB, Muon 40.34 dB.

They are context, not targets to match.
