#!/bin/bash
# GPU job: Proper evaluation of best checkpoints.
# Each checkpoint was trained on kodim01.png only.
# Evaluate each one on kodim01 only to verify training metrics.
set -e
cd /home/user

echo "=== GPU: Proper Evaluation ==="
echo "Start: $(date)"

python3 - <<'PYEOF'
import torch
import numpy as np
from PIL import Image
import json
import os
import sys
sys.path.insert(0, '/home/user')
from method.inr import create_model
from method.metrics import psnr, ssim, LPIPSMetric

device = torch.device('cuda')

# Checkpoints to evaluate (all trained on kodim01.png)
checkpoints = [
    ('relu_mlp', 'adam'),
    ('relu_mlp', 'muon'),
    ('relu_ffn', 'adam'),
    ('relu_ffn', 'muon'),
]

# Training image
train_img = Image.open('/home/user/data/kodak/kodim01.png').convert('RGB')
train_np = np.array(train_img).astype(np.float32) / 255.0
H, W, C = train_np.shape
img_tensor = torch.from_numpy(train_np).permute(2, 0, 1).to(device)

x = torch.linspace(-1, 1, W, device=device)
y = torch.linspace(-1, 1, H, device=device)
yy, xx = torch.meshgrid(y, x, indexing='ij')
coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)

lpips_fn = LPIPSMetric(device=device)

results = {}
for arch, opt in checkpoints:
    ckpt_name = f'{arch}_{opt}_best.pt'
    ckpt_path = f'/home/user/checkpoints/{ckpt_name}'
    if not os.path.exists(ckpt_path):
        print(f"WARNING: {ckpt_name} not found, skipping")
        continue

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt['model_state']
    saved_args = ckpt.get('args', {})

    # Reconstruct model with same config
    saved_arch = saved_args.get('arch', arch)
    num_freq = saved_args.get('num_frequencies', 256)
    hidden_dim = saved_args.get('hidden_dim', 300)
    num_layers = saved_args.get('num_layers', 5)

    if saved_arch == 'relu_ffn':
        model = create_model(saved_arch, out_dim=3, num_frequencies=num_freq, hidden_dim=hidden_dim)
    else:
        model = create_model(saved_arch, out_dim=3, hidden_dim=hidden_dim, num_layers=num_layers)

    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        pred_flat = model(coords)
        pred = pred_flat.reshape(H, W, C).permute(2, 0, 1)
        pred = torch.clamp(pred, 0, 1)

        p_psnr = psnr(pred.unsqueeze(0), img_tensor.unsqueeze(0)).item()
        p_ssim = ssim(pred, img_tensor)
        p_lpips = lpips_fn(pred, img_tensor)

    name = f'{arch}_{opt}'
    results[name] = {
        'psnr': round(p_psnr, 2),
        'ssim': round(p_ssim, 4),
        'lpips': round(p_lpips, 4),
        'checkpoint': ckpt_name,
        'arch': saved_arch,
        'note': 'Evaluated on kodim01 (training image)',
    }
    print(f'{name}: PSNR={p_psnr:.2f}, SSIM={p_ssim:.4f}, LPIPS={p_lpips:.4f}')

# Write results
out = {'experiments': {'image_overfitting_kodak': {'results': results}}}
os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nResults written to scoring/scores.json")

# Compare with reference
ref = {
    'relu_mlp_adam': {'psnr': 22.83, 'ssim': 0.546, 'lpips': 0.653},
    'relu_mlp_muon': {'psnr': 30.04, 'ssim': 0.813, 'lpips': 0.290},
    'relu_ffn_adam': {'psnr': 31.21, 'ssim': 0.846, 'lpips': 0.192},
    'relu_ffn_muon': {'psnr': 40.34, 'ssim': 0.966, 'lpips': 0.019},
}
print("\n=== Comparison with reference ===")
for name, r in results.items():
    ref_r = ref.get(name, {})
    paper_psnr = ref_r.get('psnr', 'N/A')
    gap = f"{r['psnr'] - paper_psnr:+.2f}" if paper_psnr != 'N/A' else 'N/A'
    print(f'{name}: paper={paper_psnr}, repro={r["psnr"]}, gap={gap}')

PYEOF

echo "=== Done ==="
echo "End: $(date)"
