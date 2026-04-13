# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13] - method_runs
- Muon optimizer with Newton-Schulz orthogonalization implemented
- All INR architectures implemented: ReLU MLP, ReLU FFN, Gaussian MLP, SIREN, WIRE, FINER
- Training pipeline with PSNR, SSIM, LPIPS metrics working
- First successful GPU run: `relu_mlp + adam` achieved PSNR=23.97 (500 epochs, 30s)
- Container built successfully with LPIPS weights pre-bundled
- Bugs found and fixed: Muon aux_lr param group bug

## Stop Justification
- Not yet at core_claim — waiting for Muon training to complete with fix
