# Experiments

## image_overfitting_kodak
Tests whether INR training with different optimizers (Adam vs Muon) produces different reconstruction quality on natural images. Trains INR models from scratch on each of 24 natural images and measures how well the network can reconstruct the image. The key comparison is between the same architecture with different optimizers to isolate the effect of optimization strategy.

## image_overfitting_core_claim
Tests the paper's central claim: that ReLU MLPs trained with Muon can match the reconstruction quality of ReLU FFNs trained with Adam. This directly tests whether the optimizer change can substitute for architectural Fourier Feature encoding.

Both experiments also report parameter count as a constraint metric. The optimizer-only claim is meaningful only if improvements are not obtained by increasing model capacity.

Current `scoring/scores.json` summarizes the completed real-Kodak subset available at evaluation time. To keep interrupted runs honest, the evaluator now compares methods only on the shared completed image subset rather than averaging each method over whatever records happen to exist. As of the historical twelve-image expansion, the artifact set covers `kodim01` through `kodim12`; the corrected beta-0.9 rerun writes the same method names and metrics into a fresh artifact tree over that same twelve-image subset before any further extension.
