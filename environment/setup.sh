#!/bin/bash
# Install Python packages via uv from PyPI (uses shared UV cache on build host).
set -e

# PyTorch with CUDA 12.4 support
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3

# Core scientific computing
uv pip install --system numpy scipy matplotlib pillow imageio tqdm 2>&1 | tail -3

# LPIPS for perceptual metric
uv pip install --system lpips 2>&1 | tail -3
