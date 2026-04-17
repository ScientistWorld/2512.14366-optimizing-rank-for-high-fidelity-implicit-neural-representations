"""Export method checkpoints to method-agnostic evaluation records.

This is a bridge for checkpoints created before method.train wrote prediction
artifacts directly.  It belongs in method/ because it reconstructs the INR
model and renders predictions from method-specific checkpoints.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inr import create_model


def parse_args():
    parser = argparse.ArgumentParser(description='Export INR checkpoints to PNG predictions and records')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--pattern', type=str, default='*_best.pt')
    return parser.parse_args()


def relpath(path):
    path = os.path.abspath(path)
    try:
        return os.path.relpath(path, '/home/user')
    except ValueError:
        return path


def model_from_checkpoint_args(arch, saved_args, out_dim=3):
    hidden_dim = saved_args.get('hidden_dim', 300)
    num_layers = saved_args.get('num_layers', 5)
    if arch == 'relu_mlp':
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers)
    if arch == 'relu_ffn':
        return create_model(
            arch, out_dim=out_dim,
            num_frequencies=saved_args.get('num_frequencies', 256),
            hidden_dim=hidden_dim,
            sigma=saved_args.get('sigma', 10.0),
        )
    if arch == 'gaussian_mlp':
        return create_model(
            arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers,
            a=saved_args.get('gauss_a', 0.0236),
        )
    if arch == 'gaussian_ffn':
        return create_model(
            arch, out_dim=out_dim,
            num_frequencies=saved_args.get('num_frequencies', 256),
            hidden_dim=hidden_dim,
            sigma_enc=saved_args.get('sigma', 10.0),
            a=saved_args.get('gauss_a', 0.0236),
        )
    if arch == 'siren':
        return create_model(
            arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers,
            omega0=saved_args.get('omega0', 40.0),
            omega_hidden=saved_args.get('omega_hidden', 40.0),
        )
    if arch == 'wire':
        return create_model(
            arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers,
            sigma=saved_args.get('sigma_wire', saved_args.get('sigma', 10.0)),
            omega=saved_args.get('omega_wire', 20.0),
        )
    if arch == 'finer':
        return create_model(
            arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers,
            omega0=saved_args.get('omega0', 40.0),
            omega_hidden=saved_args.get('omega_hidden', 40.0),
        )
    raise ValueError(f'Unsupported architecture: {arch}')


def render(model, image_path, device):
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    h, w, c = img_np.shape
    x = torch.linspace(-1, 1, w, device=device)
    y = torch.linspace(-1, 1, h, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    with torch.no_grad():
        pred = model(coords)
        pred = pred.reshape(h, w, c).clamp(0, 1).cpu().numpy()
    pred = (pred * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pred)


def export_one(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = ckpt.get('args', {})
    arch = saved_args['arch']
    optimizer = saved_args['optimizer']
    image_path = saved_args['image']
    method_name = f'{arch}_{optimizer}'

    model = model_from_checkpoint_args(arch, saved_args, out_dim=3).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    output_dir = os.path.dirname(ckpt_path)
    pred_path = os.path.join(output_dir, f'{method_name}_best.png')
    record_path = os.path.join(output_dir, f'{method_name}_record.json')
    render(model, image_path, device).save(pred_path)

    num_params = sum(p.numel() for p in model.parameters())
    record = {
        'format_version': 1,
        'experiment': 'image_overfitting_kodak',
        'method_name': method_name,
        'architecture': arch,
        'optimizer': optimizer,
        'target_image': relpath(image_path),
        'prediction_image': relpath(pred_path),
        'checkpoint': relpath(ckpt_path),
        'num_params': int(num_params),
        'best_epoch': int(ckpt.get('epoch', 0)),
        'reported_metrics': ckpt.get('metrics', {}),
        'training_args': saved_args,
    }
    with open(record_path, 'w') as f:
        json.dump(record, f, indent=2)
    return record_path


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    ckpt_files = sorted(glob.glob(os.path.join(args.checkpoint_dir, '**', args.pattern), recursive=True))
    if not ckpt_files:
        raise SystemExit(f'No checkpoints matching {args.pattern} under {args.checkpoint_dir}')

    for ckpt_path in ckpt_files:
        record_path = export_one(ckpt_path, device)
        print(f'exported {record_path}')


if __name__ == '__main__':
    main()
