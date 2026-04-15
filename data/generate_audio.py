"""
Generate synthetic audio signal to substitute for the Bach Cello Suite.
Creates a 1D audio signal with multiple frequency components, suitable for INR audio overfitting.
"""
import numpy as np
import sys

def generate_audio(duration_sec=6, sample_rate=16384, seed=42):
    """
    Generate synthetic audio with multiple frequency components.
    Simulates the frequency range of the Bach cello prelude.
    """
    np.random.seed(seed)
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, dtype=np.float64)

    audio = np.zeros(n_samples, dtype=np.float64)

    # Fundamental frequency (Bach cello prelude, BWV 1007 - G major)
    # First part: G major scale and arpeggios
    freqs_base = [196.0, 246.94, 293.66, 392.0, 493.88, 587.33, 783.99]  # G major scale
    for f in freqs_base:
        audio += 0.15 * np.sin(2 * np.pi * f * t + np.random.rand() * 2 * np.pi)

    # Harmonic overtones
    for f in freqs_base:
        for k in range(2, 6):
            audio += 0.1 / k * np.sin(2 * np.pi * f * k * t + np.random.rand() * 2 * np.pi)

    # Slow modulation envelope (like a cello bow)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)  # slow modulation
    envelope = np.clip(envelope, 0.1, 1.0)
    audio *= envelope

    # High frequency detail
    audio += 0.05 * np.random.randn(n_samples).astype(np.float64)

    # Normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    return audio, sample_rate


def save_audio(audio, sample_rate, output_path):
    """Save audio as WAV file."""
    import struct

    audio_int = (audio * 32767).astype(np.int16)

    with open(output_path, 'wb') as f:
        # WAV header
        channels = 1
        bits_per_sample = 16
        byte_rate = sample_rate * channels * bits_per_sample // 8
        data_size = len(audio_int) * 2

        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + data_size))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<I', 16))  # subchunk1 size
        f.write(struct.pack('<H', 1))   # audio format (PCM)
        f.write(struct.pack('<H', channels))
        f.write(struct.pack('<I', sample_rate))
        f.write(struct.pack('<I', byte_rate))
        f.write(struct.pack('<H', channels * bits_per_sample // 8))  # block align
        f.write(struct.pack('<H', bits_per_sample))
        f.write(b'data')
        f.write(struct.pack('<I', data_size))
        f.write(audio_int.tobytes())

    return output_path


if __name__ == '__main__':
    output_path = sys.argv[1] if len(sys.argv) > 1 else 'data/audio/bach.wav'
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    audio, sr = generate_audio()
    save_audio(audio, sr, output_path)
    size_kb = os.path.getsize(output_path) // 1024
    print(f"Generated {output_path} ({size_kb}KB, {len(audio)/sr:.1f}s at {sr}Hz)")
