#!/bin/bash
# GPU diagnostic: Verify model produces correct output on training image.
set -e
cd /home/user

echo "=== GPU: Diagnostic ==="
echo "Start: $(date)"

python3 - <<'PYEOF'
import torch
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, '/home/user')
from method.inr import create_model
from method.metrics import psnr, ssim, LPIPSMetric

device = torch.device('cuda')
ckpt = torch.load('/home/user/checkpoints/relu_mlp_muon_best.pt', map_location=device)
state = ckpt['model_state']
args = ckpt.get('args', {})

arch = args.get('arch')
num_freq = args.get('num_frequencies', 256)
hidden_dim = args.get('hidden_dim', 300)

print(f"Checkpoint arch={arch}, num_frequencies={num_freq}, hidden_dim={hidden_dim}")

# Create model with same config
if arch == 'relu_ffn':
    model = create_model(arch, out_dim=3, num_frequencies=num_freq, hidden_dim=hidden_dim)
else:
    model = create_model(arch, out_dim=3, hidden_dim=hidden_dim, num_layers=args.get('num_layers', 5))

model.load_state_dict(state)
model = model.to(device)
model.eval()

# Load training image
img = Image.open('/home/user/data/kodak/kodim01.png').convert('RGB')
img_np = np.array(img).astype(np.float32) / 255.0
H, W, C = img_np.shape
print(f"Image: {W}x{H}x{C}")

img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(device)
print(f"img_tensor shape: {img_tensor.shape}, range: [{img_tensor.min():.4f}, {img_tensor.max():.4f}]")

# Generate coords
x = torch.linspace(-1, 1, W, device=device)
y = torch.linspace(-1, 1, H, device=device)
yy, xx = torch.meshgrid(y, x, indexing='ij')
coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
print(f"coords shape: {coords.shape}, range: [{coords.min():.4f}, {coords.max():.4f}]")

# Predict
with torch.no_grad():
    pred_flat = model(coords)
    print(f"model output shape: {pred_flat.shape}, range: [{pred_flat.min():.4f}, {pred_flat.max():.4f}]")

# Reshape as in evaluate.py
pred_3HW = pred_flat.reshape(H, W, C).permute(2, 0, 1)
print(f"pred_3HW shape: {pred_3HW.shape}, range: [{pred_3HW.min():.4f}, {pred_3HW.max():.4f}]")

# Also test reshape as in train.py
pred_HWC = pred_flat.reshape(H, W, C)
pred_CHW = pred_HWC.permute(2, 0, 1)
print(f"train-style reshape: shape={pred_CHW.shape}, range: [{pred_CHW.min():.4f}, {pred_CHW.max():.4f}]")

# Compute metrics both ways
p1 = pred_3HW.unsqueeze(0)
gt1 = img_tensor.unsqueeze(0)
p2 = pred_CHW.unsqueeze(0)
print(f"\nEVAL-style PSNR: {psnr(p1, gt1).item():.4f}")
print(f"TRAIN-style PSNR: {psnr(p2, gt1).item():.4f}")
print(f"EVAL-style SSIM: {ssim(pred_3HW, img_tensor):.4f}")
print(f"TRAIN-style SSIM: {ssim(pred_CHW, img_tensor):.4f}")

# Check a few specific pixel values
for row, col in [(0, 0), (100, 200), (300, 400)]:
    idx = row * W + col
    coord = coords[idx].cpu()
    pred_pixel = pred_flat[idx].cpu()
    gt_pixel = img_tensor[:, row, col].cpu()
    print(f"\nPixel[{row},{col}] @ coord={coord.tolist()}:")
    print(f"  pred: {pred_pixel.tolist()}")
    print(f"  gt:   {gt_pixel.tolist()}")

# Check prediction at corner coords
with torch.no_grad():
    corner_test = model(torch.tensor([[-1.0, -1.0]], device=device))
    print(f"\nModel at (-1,-1): {corner_test.cpu().tolist()}")
    corner_test2 = model(torch.tensor([[1.0, 1.0]], device=device))
    print(f"Model at (1,1): {corner_test2.cpu().tolist()}")

print("\nDiagnostic complete.")
PYEOF

echo "=== Done ==="
echo "End: $(date)"
