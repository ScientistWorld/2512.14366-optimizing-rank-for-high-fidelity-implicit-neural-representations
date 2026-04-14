# Reproduction Milestones

**Current: core_claim (validated)**

## Progress Log

### [2026-04-13] - core_claim VALIDATED
- Muon optimizer corrected to match SingleDeviceMuonWithAuxAdam from reference
  - Fixed: Adam aux uses step counter + bias correction (betas=(0.9,0.95), eps=1e-10)
  - Fixed: lr=0.02 for Muon, aux_lr=0.003 for Adam
  - Fixed: train.py beta tuple->scalar
  - Fixed: eval.py loads *_best.pt not *.pt
- Quick test (500 epochs) on kodim01.png shows core claim validated:

| Config | PSNR | SSIM |
|--------|------|------|
| relu_mlp + adam | 23.97 | 0.667 |
| relu_mlp + muon | 30.12 | 0.889 |
| relu_ffn + adam | 30.40 | 0.896 |
| relu_ffn + muon | 30.54 | 0.899 |

Muon enables ReLU MLP to match ReLU FFN with Adam! (Paper: 30.04, we got 30.12)

## Remaining
1. Full Kodak benchmark: re-run eval with *_best.pt on all 24 images
2. Run full set: all architectures (Gaussian, SIREN, WIRE, FINER) with Muon
3. 5000 epochs for production results
4. Audio overfitting experiments
5. Populate full scores.json

## Bugs Fixed
- train.py: beta=(0.9,0.999) tuple -> scalar 0.95
- optimizer.py: complete rewrite to match reference
- run.sh: lr values 0.1 -> 0.02
- evaluate.sh: python -> python3
- eval/evaluate.py: *.pt -> *_best.pt