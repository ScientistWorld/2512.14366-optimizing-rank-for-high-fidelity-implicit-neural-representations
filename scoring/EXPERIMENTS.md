# Experiments

## image_overfitting_kodak

Scores reconstruction quality on the Kodak image suite. Each method is evaluated from saved artifacts for the common set of completed images, and the evaluator reports image fidelity, perceptual similarity, and parameter count. This experiment measures overall signal-fitting quality under fixed data and artifact rules.

## image_overfitting_core_claim

Scores the capacity-controlled comparison that defines the central trade-off for this gym: improving image reconstruction quality while keeping model size in check. It uses the same Kodak artifact records as the full benchmark but focuses on the methods needed to judge whether quality improves without being explained by a larger parameter budget.

Both experiments include `param_count` as a constraint metric. A method that improves visual metrics by silently increasing model capacity should not be treated as a clean scientific improvement.

Current `scoring/scores.json` summarizes the completed all-24-image Kodak artifact set. `scripts/reproduce.sh` can rebuild the same records through resumable shards, and `scripts/evaluate.sh` scores only completed artifacts that are shared across compared methods.
