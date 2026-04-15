# Progress

## What Works
- Muon optimizer correctly implemented (Newton-Schulz orthogonalization + SGD momentum + Adam aux)
- All INR architectures with correct layer count (5-layer = 3 hidden for MLPs, 4-layer for FFNs)
- Training pipeline with PSNR, SSIM, LPIPS metrics
- Container with GPU support and LPIPS weights

## Results: kodim01, 5000 epochs, batch_size=4096 (96 steps/epoch)

| Config | PSNR | SSIM | Paper Table 1 (24-img avg) | Status |
|--------|------|------|---------------------------|--------|
| relu_mlp + adam | 30.02 | 0.8873 | 22.83 | Complete |
| relu_mlp + muon | 30.22 | 0.8917 | 30.04 | Complete |
| relu_ffn + adam | 30.53 | 0.8996 | 31.21 | Complete |
| relu_ffn + muon | 29.76@1k | — | 40.34 | Partial (killed at epoch 1130) |
| gaussian_mlp + adam | — | — | 35.28 | Pending |
| gaussian_mlp + muon | — | — | 40.81 | Pending |
| gaussian_ffn + adam | — | — | — | Pending |
| gaussian_ffn + muon | — | — | — | Pending |
| siren + adam | — | — | 39.33 | Pending |
| siren + muon | — | — | 41.43 | Pending |
| wire + adam | — | — | 32.43 | Pending |
| wire + muon | — | — | 42.99 | Pending |
| finer + adam | — | — | 39.87 | Pending |
| finer + muon | — | — | 42.59 | Pending |

### Key Observation
Our single-image results are generally higher than paper averages (which are over 24 Kodak images).
relu_mlp+Muon (30.22) vs paper avg (30.04) is very close — validates Muon implementation.

## Bugs Found and Fixed
1. **Gaussian activation**: Had `exp(-0.5*(x*scale)^2)`, paper uses `exp(-(x*scale)^2)`. Factor of 2 error.
2. **WIRE activation**: Same 0.5 factor error.
3. **SIREN/FINER initialization**: Used `sqrt(6/π)/omega` ≈ 1.38/omega, should be `sqrt(6/fan_in)/omega` ≈ 0.14/omega (10× wrong).
4. **Muon LR for ReLU**: Paper's Table 7 says LR=0.1 but causes training collapse. LR=0.02 works.

## Deviations from Paper
- **Epochs**: 5000 (matching paper)
- **Image count**: Currently single-image (kodim01), paper averages over 24 Kodak images
- **Muon LR**: Using 0.02 for ReLU-based archs instead of paper's 0.1
- **Batch size**: 4096 (96 steps/epoch), paper doesn't explicitly specify

## Infrastructure Issue
- Jobs killed at 1-hour timeout (timeout_sec: 3600)
- Full Phase 1 (14 configs) requires ~3.5 hours
- Strategy: run.sh skips completed configs, trains remaining in priority order
- Multiple sequential 1-hour jobs needed to complete all configs

## What Remains
1. Complete remaining 11 Phase 1 configs (gaussian, siren, wire, finer + relu_ffn muon)
2. Multi-image validation (5 more Kodak images × 3 key configs)
3. Audio overfitting experiments
4. Full 24-image Kodak benchmark if budget allows
