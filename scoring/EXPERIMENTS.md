# Experiments

## image_overfitting_kodak
Tests whether INR training with different optimizers (Adam vs Muon) produces different reconstruction quality on natural images. Trains INR models from scratch on each of 24 natural images and measures how well the network can reconstruct the image. The key comparison is between the same architecture with different optimizers to isolate the effect of optimization strategy.

## image_overfitting_core_claim
Tests the paper's central claim: that ReLU MLPs trained with Muon can match the reconstruction quality of ReLU FFNs trained with Adam. This directly tests whether the optimizer change can substitute for architectural Fourier Feature encoding.

## audio_overfitting_bach
Tests whether the optimizer effect extends to audio signals (1D continuous waveforms). Trains INR models on audio clips and measures reconstruction quality using SNR and SI-SNR metrics.