#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~777 MB
# Estimated disk usage after extraction: ~777 MB
#
# Kodak dataset (24 images) is fetched from the original r0k.us host used
# by the paper's citation.
# AlexNet weights are cached for LPIPS because compute nodes have no internet.
#
# Bach audio is also GENERATED as synthetic multi-frequency audio.
#
set -e

cd "$(dirname "$0")/.."

# Download Kodak image suite.
KODAK_DIR="data/kodak"
mkdir -p "$KODAK_DIR"
for i in $(seq -w 1 24); do
    target="$KODAK_DIR/kodim${i}.png"
    url="https://r0k.us/graphics/kodak/kodak/kodim${i}.png"
    if [ ! -s "$target" ]; then
        echo "Downloading $target..."
        curl -L -f --retry 3 --connect-timeout 20 -o "$target" "$url"
    fi
done

# Cache torchvision AlexNet weights used by LPIPS(net='alex').
TORCH_WEIGHT_DIR="data/downloads/torch/hub/checkpoints"
mkdir -p "$TORCH_WEIGHT_DIR"
ALEXNET_WEIGHT="$TORCH_WEIGHT_DIR/alexnet-owt-7be5be79.pth"
if [ ! -s "$ALEXNET_WEIGHT" ]; then
    echo "Downloading AlexNet weights for LPIPS..."
    curl -L -f --retry 3 --connect-timeout 20 \
        -o "$ALEXNET_WEIGHT" \
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
fi

# Generate synthetic Bach audio
AUDIO_DIR="data/audio"
mkdir -p "$AUDIO_DIR"
if [ ! -f "$AUDIO_DIR/bach.wav" ]; then
    echo "Generating synthetic Bach audio..."
    PYTHONPATH=/dev/shm/pkgs python3 data/generate_audio.py "$AUDIO_DIR/bach.wav"
else
    echo "Bach audio already exists, skipping generation."
fi

echo "Download/generation script complete."
