# Problem Definition

## Task

Fit coordinate-based neural representations to natural signals. Given a target signal and normalized coordinates, a method must learn a continuous function that maps each coordinate to the corresponding signal value and then emit reconstruction artifacts that can be scored by the shared evaluator.

The primary reproduced benchmark is single-image overfitting on the 24-image Kodak suite. Each image is treated as an independent fitting problem: the model sees only the target image it is fitting and is evaluated by reconstructing that same image.

## Why It Matters

Coordinate-based neural representations are used to model images, audio, geometry, medical scans, and view-synthesis scenes as continuous functions. Their practical value depends on whether they can preserve fine detail under fixed data and model-capacity budgets. A useful improvement should raise reconstruction fidelity without relying on extra target data, pretrained reconstruction shortcuts, or hidden increases in parameter count.

## Success Criteria

A successful method should:
- Improve reconstruction fidelity on the provided signals.
- Preserve perceptual and structural detail, not just average pixel accuracy.
- Report model size so quality gains can be interpreted against capacity.
- Generalize across multiple target images rather than succeeding on one cherry-picked example.
- Produce reusable prediction artifacts that can be scored by `scripts/evaluate.sh`.

## Key Challenges

1. **High-frequency detail**: Fine textures, edges, and sharp transitions are difficult to reconstruct accurately.
2. **Capacity control**: Improvements should not come only from using more parameters.
3. **Perceptual quality**: Numerically small pixel errors can still produce visible artifacts.
4. **Robust aggregation**: Scores should be computed over a common completed image set across methods.
