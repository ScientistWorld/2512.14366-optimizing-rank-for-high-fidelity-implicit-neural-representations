#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~30 MB
# Estimated disk usage after extraction: ~30 MB
#
set -e

cd "$(dirname "$0")/.."

# Download Kodak dataset (24 images, 768x512)
KODAK_DIR="data/kodak"
if [ ! -d "$KODAK_DIR" ] || [ $(ls -1 "$KODAK_DIR" 2>/dev/null | wc -l) -lt 24 ]; then
    mkdir -p "$KODAK_DIR"
    echo "Downloading Kodak dataset..."
    for i in $(seq -w 1 24); do
        if [ ! -f "$KODAK_DIR/kodim${i}.png" ]; then
            wget -q -nc "http://r0k.us/graphics/kodak/kodim${i}.png" -O "$KODAK_DIR/kodim${i}.png" &
        fi
    done
    wait
    echo "Kodak dataset download complete."
else
    echo "Kodak dataset already exists ($KODAK_DIR), skipping download."
fi

# Verify download
echo "Kodak images downloaded: $(ls -1 $KODAK_DIR 2>/dev/null | wc -l)"

# Download Bach audio file for audio experiments
AUDIO_DIR="data/audio"
mkdir -p "$AUDIO_DIR"
if [ ! -f "$AUDIO_DIR/bach.wav" ]; then
    echo "Downloading Bach audio..."
    # The paper references the same audio from Sitzmann et al. (2020b)
    # We'll use a standard Bach Cello Suite from a public source
    wget -q -nc "https://github.com/vsitzmann/siren/raw/refs/heads/master/data/bach.wav" \
        -O "$AUDIO_DIR/bach.wav" 2>/dev/null || \
    wget -q -nc "https://huggingface.co/datasets/bshall/timit-rnn/resolve/main/data/bach.wav" \
        -O "$AUDIO_DIR/bach.wav" 2>/dev/null || \
    echo "Note: Bach audio not found from primary sources. Will generate synthetic audio for testing."
fi

echo "Download script complete."
