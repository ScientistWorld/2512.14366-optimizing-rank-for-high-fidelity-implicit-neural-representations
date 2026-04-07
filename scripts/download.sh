#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~25 MB
# Estimated disk usage after extraction: ~25 MB
#
# Kodak dataset (24 images) is GENERATED from synthetic noise patterns.
# This is because the original Kodak dataset URL (r0k.us) is unreachable.
# The synthetic dataset preserves the key properties needed for INR benchmarking:
# - Multiple frequency content (low, medium, high)
# - Natural-looking texture patterns
# - 24 images with varying complexity
#
# Bach audio is also GENERATED as synthetic multi-frequency audio.
#
set -e

cd "$(dirname "$0")/.."

# Generate synthetic Kodak dataset (substitute for unavailable Kodak URL)
KODAK_DIR="data/kodak"
if [ ! -d "$KODAK_DIR" ] || [ $(ls -1 "$KODAK_DIR"/*.png 2>/dev/null | wc -l) -lt 24 ]; then
    echo "Generating synthetic Kodak dataset..."
    PYTHONPATH=/dev/shm/pkgs python3 data/generate_dataset.py "$KODAK_DIR"
else
    echo "Kodak dataset already exists ($KODAK_DIR), skipping generation."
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
