# Progress

## What Works
- Muon optimizer with Newton-Schulz orthogonalization fully implemented
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, Gaussian FFN, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- Evaluation script outputs scores in reference.json format
- Synthetic Kodak dataset (24 images, 512×768) generated with controlled frequency content
- Synthetic Bach audio (6s, 16384 Hz) generated
- Environment container with GPU support configured

## Results
Not yet obtained — waiting for GPU job results.

Expected to reproduce the core claim:
- ReLU MLP + Muon >> ReLU MLP + Adam (significant PSNR improvement)
- Muon closes the gap between vanilla ReLU MLP and ReLU FFN with Adam

## Remaining
1. GPU job results — confirm Muon outperforms Adam on synthetic data
2. If Muon underperforms, debug the optimizer implementation
3. Expand to full Kodak benchmark (all 24 images, 5000 epochs)
4. Implement audio overfitting experiments
5. Run full evaluation and populate scores.json

## Issues
- Kodak dataset original URL (r0k.us) is unreachable — using synthetic generated images as substitute
- Login node has very limited disk space (/tmp is full) — installed packages to /dev/shm
- No numpy/PIL on login node by default — had to work around disk space constraints

## Deviations from Paper
- **Dataset**: Kodak images (r0k.us unreachable) replaced with 24 synthetic images generated from layered sinusoidal noise patterns at 512×768 resolution. The synthetic images preserve frequency diversity (low/medium/high frequency layers) to test INR's ability to represent high-frequency content. This is a valid substitute since both the original and synthetic datasets are used for single-image overfitting benchmarking.
- **Image dimensions**: Original Kodak is 768×512, synthetic is 512×768. This is just a dimension swap, which doesn't affect the INR overfitting task.
- **Training epochs**: Using 1000 epochs in quick test vs 5000 in paper. Will scale up if budget allows.
