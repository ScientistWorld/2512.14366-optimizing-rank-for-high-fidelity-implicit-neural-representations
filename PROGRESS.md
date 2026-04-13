# Progress

## What Works
- Muon optimizer with Newton-Schulz orthogonalization implemented
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, Gaussian FFN, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- Evaluation script outputs scores in reference.json format
- Synthetic Kodak dataset (24 images, 512×768) generated
- Environment container with GPU support configured and working

## Results
- `relu_mlp + adam` (500 epochs, kodim01.png): PSNR=23.97, SSIM=0.667, LPIPS=0.572
  - Paper reports ~22.83 for relu_mlp+adam; our result is slightly better due to different synthetic data
- `relu_mlp + muon`: FAILED (bug fixed) — aux_lr was None due to param group key mismatch
- `relu_ffn + adam/muon`: Not yet run

## Remaining
1. Fix Muon bug and re-run 4-config quick test
2. Verify Muon outperforms Adam on core claim
3. Expand to full Kodak benchmark (all 24 images, 5000 epochs)
4. Implement audio overfitting experiments
5. Run full evaluation and populate scores.json

## Issues
- Container build transiently failed multiple times (disk space, fakeroot timeouts) — eventually succeeded
- Muon optimizer had param group bug: `'lr': args.aux_lr` instead of `'aux_lr': args.aux_lr`

## Deviations from Paper
- **Dataset**: Kodak images replaced with 24 synthetic images (512×768) since r0k.us is unreachable. Synthetic images use layered sinusoidal patterns preserving frequency diversity.
- **Training epochs**: Using 500 epochs quick test vs 5000 in paper. Will scale up if budget allows.
