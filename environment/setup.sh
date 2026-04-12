#!/bin/bash
# Install Python packages into the container overlay.
# This runs in the restricted overlay environment on the login node.
set -e

# PyTorch with CUDA 12.1 support
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3

# Core scientific computing
uv pip install --system numpy scipy matplotlib pillow imageio imageio-ffmpeg tqdm 2>&1 | tail -3

# LPIPS for perceptual metric
uv pip install --system lpips 2>&1 | tail -3
