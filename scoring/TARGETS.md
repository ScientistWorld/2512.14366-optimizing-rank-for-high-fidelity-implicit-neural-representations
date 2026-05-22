# Evaluation Targets

## image_overfitting_kodak

Fit the provided Kodak images independently and evaluate the reconstruction of each target image from saved artifacts.

- **Primary metric:** PSNR in dB, higher is better.
- **Secondary metric:** SSIM, higher is better.
- **Perceptual metric:** LPIPS, lower is better.
- **Constraint metric:** `param_count`, lower is better when quality is comparable.

This target rewards methods that improve fidelity across the full image suite, not a single selected image.

## image_overfitting_core_claim

Evaluate the central capacity-controlled claim: stronger reconstruction quality should be achieved without hiding the gain in a larger model.

- **Primary metric:** PSNR in dB, higher is better.
- **Perceptual metric:** LPIPS, lower is better.
- **Constraint metric:** `param_count`, lower is better.
- **Key comparison:** methods should improve reconstruction metrics while keeping parameter count comparable to the reproduced baseline group.

Future agents should optimize these targets by producing better artifact records under the same data, metric, and capacity-reporting rules.
