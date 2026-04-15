# Progress

## What Works
- Muon optimizer correctly implemented (Newton-Schulz orthogonalization + SGD momentum + Adam aux)
- All INR architectures with correct layer count (5-layer = 3 hidden for MLPs, 4-layer for FFNs)
- Training pipeline with PSNR, SSIM, LPIPS metrics
- Container with GPU support and LPIPS weights

## Results After Bug Fixes (1000 epochs, kodim01, single image)

| Config | PSNR | Paper Table 1 | Paper Table 7 (kodim01) | Notes |
|--------|------|--------------|------------------------|-------|
| relu_mlp + adam | 29.76 | 22.83 | 20.17 | Excellent, above paper avg! |
| relu_ffn + adam | 30.42 | 31.21 | 28.68 | Good |
| siren + muon | 30.15 | 41.43 | 39.92 | Muon LR=0.003 works; siren init still needs 5000 epochs |
| relu_mlp + muon (LR=0.1) | 16.93 | 30.04 | 26.30 | LR too high, collapsed |
| gaussian_mlp + adam | 17.50 | 35.28 | 33.77 | Activation bug (now fixed) |
| siren + adam | 21.91 | 39.33 | 36.96 | Init bug (now fixed) |

## Bugs Found and Fixed
1. **Gaussian activation**: Had `exp(-0.5*(x*scale)^2)`, paper uses `exp(-(x*scale)^2)`. Factor of 2 error.
2. **WIRE activation**: Same 0.5 factor error.
3. **SIREN/FINER initialization**: Used `sqrt(6/π)/omega` ≈ 1.38/omega, should be `sqrt(6/fan_in)/omega` ≈ 0.14/omega (10× wrong).
4. **Muon LR for ReLU**: Paper's Table 7 says LR=0.1 but causes training collapse. LR=0.02 works (from previous agent's tuning).

## Deviations from Paper
- **Epochs**: Currently testing at 1000, paper uses 5000
- **Image count**: Single-image validation, paper averages over 24 Kodak images
- **Muon LR**: Using 0.02 for ReLU-based archs instead of paper's 0.1

## What Remains
1. Comprehensive run (5000 epochs, all archs, kodim01 + 5 more images) — submitted
2. Audio overfitting experiments
3. Full 24-image Kodak benchmark if budget allows
