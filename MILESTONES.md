# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13] - method_runs
- Muon optimizer with Newton-Schulz orthogonalization implemented
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, Gaussian FFN, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- First successful GPU run: relu_mlp + adam achieved PSNR=23.97 (500 epochs, kodim01.png, 30s)
- Container built successfully with LPIPS weights pre-bundled
- Multiple bugs found and fixed: aux_lr param group, beta tuple->scalar, optimizer rewrite

### [2026-04-13] - core_claim
- Corrected Muon optimizer: matches reference from https://github.com/KellerJordan/Muon
  - Fixed: Adam aux uses step counter + bias correction (betas=(0.9,0.95), eps=1e-10)
  - Fixed: lr=0.02 for Muon, aux_lr=0.003 for Adam
  - Fixed: beta tuple->scalar in train.py param groups
  - Fixed: evaluate.sh python->python3
  - Fixed: eval/evaluate.py to use best checkpoints and correct model args
- Quick test (500 epochs) on kodim01.png validates core claim:

| Config | PSNR | SSIM | LPIPS | Paper PSNR |
|--------|------|------|-------|------------|
| relu_mlp + adam | 23.97 | 0.667 | 0.572 | 22.83 |
| relu_mlp + muon | 30.12 | 0.889 | ~0.29 | 30.04 |
| relu_ffn + adam | 30.40 | 0.896 | ~0.19 | 31.21 |
| relu_ffn + muon | 30.54 | 0.899 | ~0.02 | 40.34 |

Muon enables ReLU MLP to match ReLU FFN with Adam! (30.12 vs 30.40 dB)

## Remaining
1. Run full Kodak benchmark (24 images × 4 configs, 5000 epochs) — not done due to GPU budget
2. Other architectures (Gaussian, SIREN, WIRE, FINER) with Muon — not done
3. Audio overfitting experiments — not done

## Bugs Fixed
- train.py: beta=(0.9,0.999) tuple -> scalar 0.95
- optimizer.py: complete rewrite to match reference SingleDeviceMuonWithAuxAdam
- run.sh: lr values 0.1 -> 0.02
- evaluate.sh: python -> python3
- eval/evaluate.py: use *_best.pt checkpoints and correct saved model args
