#!/bin/bash
# Install Python packages into the container overlay.
set -e

# PyTorch with CUDA 12.1 support
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Core scientific computing
uv pip install --system numpy scipy matplotlib pillow

# LPIPS for perceptual metric
uv pip install --system lpips

# imageio for loading various image formats
uv pip install --system imageio imageio-ffmpeg

# tqdm for progress bars
uv pip install --system tqdm
