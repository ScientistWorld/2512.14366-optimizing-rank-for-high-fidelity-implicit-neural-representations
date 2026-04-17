# Evaluation Targets

## image_overfitting_kodak

Train each INR independently on Kodak images and evaluate the reconstruction of the same image. The paper reports Table 1 as a 24-image mean; this reproduction currently targets the same protocol and can aggregate any subset of Kodak records emitted under `checkpoints/`.

- **Primary metric:** PSNR in dB, higher is better
- **Secondary metric:** SSIM, higher is better
- **Perceptual metric:** LPIPS, lower is better
- **Constraint metric:** `param_count`, lower is better and used to verify that optimizer changes do not add model capacity

## image_overfitting_core_claim

The core claim is that changing the optimizer to Muon lets a vanilla ReLU MLP approach the quality of a ReLU Fourier Feature Network trained with Adam, while keeping the ReLU MLP architecture and parameter count unchanged.

- **Primary metric:** PSNR in dB, higher is better
- **Perceptual metric:** LPIPS, lower is better
- **Constraint metric:** `param_count`, lower is better
- **Key comparison:** `relu_mlp_muon` should substantially improve over `relu_mlp_adam` and approach `relu_ffn_adam`
