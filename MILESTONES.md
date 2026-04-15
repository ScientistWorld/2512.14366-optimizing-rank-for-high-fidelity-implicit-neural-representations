# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13] - method_runs
- Muon optimizer with Newton-Schulz orthogonalization implemented
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, Gaussian FFN, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- Container built successfully with LPIPS weights pre-bundled

### [2026-04-13] - core_claim (previous agent, 500 epochs, 2 hidden layers)
- relu_mlp + Muon: PSNR=30.12 vs relu_ffn + Adam: PSNR=30.40 — core claim validated
- But used wrong layer count (2 hidden instead of 3)

### [2026-04-15] - method_runs (corrected architecture)
- Fixed layer count: 3 hidden layers (paper: "5-layer MLP comprising three hidden layers")
- Fixed Gaussian/WIRE activation: removed erroneous 0.5 factor in exponential
- Fixed SIREN/FINER initialization: sqrt(6/fan_in) instead of sqrt(6/π)
- Verified relu_mlp + Adam gets PSNR=29.76 (improved from 23.97 with correct layers)
- Verified relu_ffn + Adam gets PSNR=30.42 (consistent)
- Verified siren + Muon gets PSNR=30.15 (Muon LR=0.003 works)
- Found Muon LR=0.1 causes training collapse for ReLU architectures — using 0.02 instead

## Bugs Fixed This Session
1. Gaussian activation: exp(-0.5*(x*scale)^2) → exp(-(x*scale)^2) [factor of 2 error]
2. WIRE activation: same 0.5 factor removed
3. SIREN hidden init: sqrt(6/π)/omega → sqrt(6/fan_in)/omega [10x wrong range]
4. FINER init: same fix as SIREN
5. Muon LR: 0.1 → 0.02 for ReLU MLP/FFN (0.1 causes collapse)

## Remaining
1. Comprehensive run with all fixes submitted — waiting for results
2. Full Kodak benchmark (6 images × key configs)
3. Audio overfitting experiments
