# Experiments

## image_overfitting_kodak
Tests whether INR training with different optimizers (Adam vs Muon) produces different reconstruction quality on natural images. Trains INR models from scratch on each of 24 natural images and measures how well the network can reconstruct the image. The key comparison is between the same architecture with different optimizers to isolate the effect of optimization strategy.

## image_overfitting_core_claim
Tests the paper's central claim: that ReLU MLPs trained with Muon can match the reconstruction quality of ReLU FFNs trained with Adam. This directly tests whether the optimizer change can substitute for architectural Fourier Feature encoding.

Both experiments also report parameter count as a constraint metric. The optimizer-only claim is meaningful only if improvements are not obtained by increasing model capacity.

Current `scoring/scores.json` summarizes the completed real-Kodak subset available at evaluation time. To keep interrupted runs honest, the evaluator compares methods only on the shared completed image subset rather than averaging each method over whatever records happen to exist. The corrected beta-0.9 artifact set now covers all 24 Kodak images (`kodim01` through `kodim24`); `scripts/reproduce.sh` can rebuild the same set through resumable shards.
