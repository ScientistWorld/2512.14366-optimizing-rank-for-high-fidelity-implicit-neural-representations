"""
Generate synthetic image dataset to substitute for Kodak.
Creates 24 images with varying frequency content to test INR high-frequency representation.
Uses numpy-based noise generation without scipy dependencies.
"""
import numpy as np
from PIL import Image
import os
import sys


def generate_image(width, height, seed, complexity=1.0):
    """
    Generate a test image with controllable frequency content.
    complexity: higher = more high-frequency detail.
    Uses layered noise without scipy dependencies.
    """
    np.random.seed(seed)
    H, W = height, width

    # Pre-compute coordinate grids
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    xx_f = xx.astype(np.float64) / W
    yy_f = yy.astype(np.float64) / H

    img = np.zeros((H, W, 3), dtype=np.float64)

    # Layer 1: Smooth base layer (low frequency)
    base_freq = 2
    base = np.sin(2 * np.pi * base_freq * xx_f) + np.sin(2 * np.pi * base_freq * yy_f)
    base += np.sin(2 * np.pi * base_freq * (xx_f + yy_f) / np.sqrt(2))
    base += np.sin(2 * np.pi * base_freq * (xx_f - yy_f) / np.sqrt(2))
    base = (base - base.min()) / (base.max() - base.min() + 1e-8)
    for c in range(3):
        img[:,:,c] += 0.3 * base

    # Layer 2: Medium frequency
    mid_freq = int(4 + 4 * complexity)
    for c in range(3):
        np.random.seed(seed + c + 100)
        # Random phase offsets
        phase_x = np.random.rand() * 2 * np.pi
        phase_y = np.random.rand() * 2 * np.pi
        phase_d1 = np.random.rand() * 2 * np.pi
        phase_d2 = np.random.rand() * 2 * np.pi

        mid = (np.sin(2 * np.pi * mid_freq * xx_f + phase_x) +
               np.sin(2 * np.pi * mid_freq * yy_f + phase_y) +
               np.sin(2 * np.pi * mid_freq * (xx_f + yy_f) / np.sqrt(2) + phase_d1) +
               np.sin(2 * np.pi * mid_freq * (xx_f - yy_f) / np.sqrt(2) + phase_d2))
        mid = (mid - mid.min()) / (mid.max() - mid.min() + 1e-8)
        img[:,:,c] += 0.3 * mid

    # Layer 3: High frequency
    hf_freq = int(10 + 10 * complexity)
    for c in range(3):
        np.random.seed(seed + c + 200)
        phase_x = np.random.rand() * 2 * np.pi
        phase_y = np.random.rand() * 2 * np.pi
        phase_d1 = np.random.rand() * 2 * np.pi
        phase_d2 = np.random.rand() * 2 * np.pi

        hf = (np.sin(2 * np.pi * hf_freq * xx_f + phase_x) +
              np.sin(2 * np.pi * hf_freq * yy_f + phase_y) +
              np.sin(2 * np.pi * hf_freq * (xx_f + yy_f) / np.sqrt(2) + phase_d1) +
              np.sin(2 * np.pi * hf_freq * (xx_f - yy_f) / np.sqrt(2) + phase_d2))
        hf = (hf - hf.min()) / (hf.max() - hf.min() + 1e-8)
        img[:,:,c] += 0.25 * complexity * hf

    # Layer 4: Geometric pattern (structured high-frequency content)
    np.random.seed(seed + 300)
    pattern_type = np.random.randint(0, 4)
    if pattern_type == 0:
        # Concentric circles
        cx, cy = W // 2, H // 2
        r = np.sqrt((xx - cx)**2 + (yy - cy)**2)
        circles = np.sin(2 * np.pi * r / (15.0 / complexity))
        circles = (circles - circles.min()) / (circles.max() - circles.min() + 1e-8)
        for c in range(3):
            img[:,:,c] += 0.2 * circles
    elif pattern_type == 1:
        # Grating
        grating = np.sin(2 * np.pi * xx / (8.0 / complexity))
        grating = (grating - grating.min()) / (grating.max() - grating.min() + 1e-8)
        for c in range(3):
            img[:,:,c] += 0.2 * grating
    elif pattern_type == 2:
        # Checkerboard-like
        cb = (np.sin(2 * np.pi * xx / (16.0 / complexity)) *
              np.sin(2 * np.pi * yy / (16.0 / complexity)))
        cb = (cb - cb.min()) / (cb.max() - cb.min() + 1e-8)
        for c in range(3):
            img[:,:,c] += 0.2 * cb
    else:
        # Diagonal lines
        lines = np.sin(2 * np.pi * (xx * 0.7 + yy * 0.7) / (10.0 / complexity))
        lines = (lines - lines.min()) / (lines.max() - lines.min() + 1e-8)
        for c in range(3):
            img[:,:,c] += 0.2 * lines

    # Layer 5: Extra noise layer for natural variation
    if complexity > 0.5:
        for c in range(3):
            np.random.seed(seed + c + 400)
            noise = np.random.rand(H, W).astype(np.float64)
            # Simple box blur approximation for smoothing
            blurred = np.zeros_like(noise)
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    ni = np.clip(np.arange(H) + di, 0, H-1)
                    nj = np.clip(np.arange(W) + dj, 0, W-1)
                    blurred += noise[ni[:, None], nj[None, :]]
            blurred /= 9.0
            detail = noise - blurred
            img[:,:,c] += 0.15 * complexity * detail

    # Normalize to [0, 1]
    for c in range(3):
        img[:,:,c] = (img[:,:,c] - img[:,:,c].min()) / (img[:,:,c].max() - img[:,:,c].min() + 1e-8)

    return img


def generate_all_images(output_dir, num_images=24, width=512, height=768):
    """Generate the full synthetic dataset."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating {num_images} images ({width}x{height}) in {output_dir}...")

    for i in range(1, num_images + 1):
        seed = i * 42 + 17
        complexity = 0.5 + 0.5 * ((i % 6) / 5.0)

        img = generate_image(width, height, seed, complexity)
        img_uint8 = (img * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_uint8, mode='RGB')

        out_path = os.path.join(output_dir, f'kodim{i:02d}.png')
        img_pil.save(out_path)
        size_kb = os.path.getsize(out_path) // 1024
        print(f"  kodim{i:02d}.png ({size_kb}KB) - complexity={complexity:.2f}")

    print(f"Done. Generated {num_images} images.")


if __name__ == '__main__':
    output_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/kodak'
    generate_all_images(output_dir)
