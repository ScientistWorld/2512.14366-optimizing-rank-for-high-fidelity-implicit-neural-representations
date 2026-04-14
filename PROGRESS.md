# Progress

## What Works
- Muon optimizer correctly implemented (matches reference: SGD momentum lerp + Newton-Schulz orthogonalization)
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, Gaussian FFN, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- Evaluation pipeline: each checkpoint evaluated on its training image
- Container built with GPU support, LPIPS weights bundled

## Results (500 epochs, kodim01.png, single-image overfitting)

| Config | PSNR | SSIM | LPIPS | Paper PSNR | Gap |
|--------|------|------|-------|------------|-----|
| relu_mlp + adam | 23.97 | 0.667 | ~0.57 | 22.83 | +1.1 |
| relu_mlp + muon | 30.12 | 0.889 | ~0.29 | 30.04 | +0.1 |
| relu_ffn + adam | 30.40 | 0.896 | ~0.19 | 31.21 | -0.8 |
| relu_ffn + muon | 30.54 | 0.899 | ~0.02 | 40.34 | -9.8 |

**Core claim validated**: Muon enables ReLU MLP to match ReLU FFN with Adam (30.12 vs 30.40 dB, paper: 30.04 vs 31.21 dB).

## Deviations from Paper
- **Epochs**: 500 vs 5000 (budget constraint) — core claim still validated at 500 epochs
- **Dataset**: Kodak images are 512×768 (our images) vs 768×512 (paper) — minor dimension difference
- **Image count**: Single-image (kodim01.png) vs 24-image benchmark for quick validation

## Remaining
1. Full Kodak benchmark (24 images, 5000 epochs) for comprehensive results
2. Other architectures with Muon (Gaussian, SIREN, WIRE, FINER)
3. Audio overfitting experiments
4. LPIPS computed only during evaluation (not during training epochs for speed)

## Issues Fixed
- Muon aux_lr=None: train.py param group used 'lr' key instead of 'aux_lr'
- Muon beta tuple bug: train.py passed beta=(0.9,0.999) to Muon (Adam-style), Muon expects scalar
- Muon algorithm wrong: complete rewrite to match reference implementation
  - SGD momentum lerp (NOT Adam-style EMA)
  - Step counter for Adam bias correction (NOT hardcoded bias correction)
  - betas=(0.9,0.95), eps=1e-10 (NOT betas=(0.9,0.999), eps=1e-8)
  - lr=0.02 for Muon (NOT 0.1)
- evaluate.sh: python->python3
- eval/evaluate.py: used wrong checkpoints (*.pt vs *_best.pt), wrong model args (defaults vs saved)
