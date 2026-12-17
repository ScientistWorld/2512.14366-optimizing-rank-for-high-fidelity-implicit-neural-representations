# Experiments

Both experiments are scored on the hidden test slice, the 12 even-numbered Kodak images. The same measurements run on the visible train slice, the 12 odd-numbered images. `briefing/evaluation.md` gives the artifact contract and failure rules.

## image_overfitting_kodak (weight 0.7)

**What it establishes:** can a vanilla ReLU MLP on raw pixel coordinates reproduce natural images with fine detail when only its training changes? The architecture (5 layers, width 300, 272,703 parameters) and the budget (5000 full-batch steps per image) are fixed. A better result therefore means the training procedure extracts more from the same model and compute, not that capacity or compute was added.

**Scored row:** `relu_mlp_muon`, scored on PSNR, SSIM, Sobel-edge PSNR, colour MAE and LPIPS.

**Context (not ranked):**
- the same MLP trained with a standard first-order optimizer, `relu_mlp_adam`;
- the Fourier-feature network trained the same standard way, `relu_ffn_adam`. This is the level that architectural changes usually reach.

Both are frozen numbers under `baselines`. They show how much of the gap between the plain MLP and an encoded architecture a training procedure closes.

## image_overfitting_kodak_ffn (weight 0.3)

**What it establishes:** do the gains of a training procedure carry over to a different architecture? Here the architecture is a ReLU network on fixed random Fourier features (B fixed in `data/ffn_fourier_B.json`, 4 layers, width 256, 264,195 parameters), with the same 5000-step budget. A procedure that only works for the plain MLP gains nothing here. One that generalizes gains in both experiments.

**Scored row:** `relu_ffn_muon`, on the same five metrics.

**Context (not ranked):** the frozen `relu_ffn_adam` baseline.

## Constraints both experiments enforce

- **Capacity.** The evaluator only accepts weights of the fixed architecture. A row with any other architecture fails as a whole, so no gain can come from extra parameters, lookup tables or stored images.
- **Coverage.** Every row is averaged over the same fixed images. A missing or broken image counts at the worst value of every metric, so skipping hard images never pays.
- **Budget.** 5000 full-batch steps per image, counting every restart and trial. The evaluator cannot observe this; the attempt grader checks it.
