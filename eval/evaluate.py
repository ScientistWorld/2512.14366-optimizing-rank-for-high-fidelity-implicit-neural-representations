"""
Evaluation script for INR experiments.
Evaluates trained checkpoints and computes PSNR, SSIM, LPIPS metrics.
Each checkpoint was trained on a single image — evaluate it on THAT image.

Outputs scores in the format expected by reference.json experiments.
"""
import torch
import numpy as np
import argparse
import json
import os
import glob
from PIL import Image
import sys

sys.path.insert(0, '/home/user')
from method.inr import create_model
from method.metrics import psnr as compute_psnr, ssim as compute_ssim
from method.metrics import LPIPSMetric


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate INR checkpoints')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory containing checkpoints')
    parser.add_argument('--data_dir', type=str, default='data/kodak',
                        help='Directory containing test images')
    parser.add_argument('--output', type=str, default='scoring/scores.json',
                        help='Output JSON file for scores')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device')
    parser.add_argument('--all_images', action='store_true',
                        help='Evaluate each checkpoint on ALL images in data_dir (not just training image)')
    return parser.parse_args()


def get_model(arch, saved_args, out_dim=3):
    """Reconstruct model with same config as training."""
    if arch == 'relu_ffn':
        num_freq = saved_args.get('num_frequencies', 256)
        hidden_dim = saved_args.get('hidden_dim', 256)
        sigma = saved_args.get('sigma', 10.0)
        return create_model(arch, out_dim=out_dim, num_frequencies=num_freq,
                           hidden_dim=hidden_dim, sigma=sigma)
    elif arch == 'gaussian_ffn':
        num_freq = saved_args.get('num_frequencies', 256)
        hidden_dim = saved_args.get('hidden_dim', 256)
        sigma_enc = saved_args.get('sigma', 10.0)
        gauss_a = saved_args.get('gauss_a', 0.0236)
        return create_model(arch, out_dim=out_dim, num_frequencies=num_freq,
                           hidden_dim=hidden_dim, sigma_enc=sigma_enc, a=gauss_a)
    elif arch == 'gaussian_mlp':
        hidden_dim = saved_args.get('hidden_dim', 300)
        num_layers = saved_args.get('num_layers', 5)
        gauss_a = saved_args.get('gauss_a', 0.0236)
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim,
                           num_layers=num_layers, a=gauss_a)
    elif arch == 'siren':
        hidden_dim = saved_args.get('hidden_dim', 300)
        num_layers = saved_args.get('num_layers', 5)
        omega0 = saved_args.get('omega0', 40.0)
        omega_hidden = saved_args.get('omega_hidden', 40.0)
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim,
                           num_layers=num_layers, omega0=omega0, omega_hidden=omega_hidden)
    elif arch == 'wire':
        hidden_dim = saved_args.get('hidden_dim', 300)
        num_layers = saved_args.get('num_layers', 5)
        sigma = saved_args.get('sigma', 10.0)
        omega = saved_args.get('omega_wire', 20.0)
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim,
                           num_layers=num_layers, sigma=sigma, omega=omega)
    elif arch == 'finer':
        hidden_dim = saved_args.get('hidden_dim', 300)
        num_layers = saved_args.get('num_layers', 5)
        omega0 = saved_args.get('omega0', 40.0)
        omega_hidden = saved_args.get('omega_hidden', 40.0)
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim,
                           num_layers=num_layers, omega0=omega0, omega_hidden=omega_hidden)
    elif arch == 'relu_mlp':
        hidden_dim = saved_args.get('hidden_dim', 300)
        num_layers = saved_args.get('num_layers', 5)
        return create_model(arch, out_dim=out_dim, hidden_dim=hidden_dim, num_layers=num_layers)
    else:
        # Fallback: try with default args
        return create_model(arch, out_dim=out_dim)


def evaluate_on_image(model, img_path, device):
    """Evaluate a model on a single image."""
    img = Image.open(img_path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    H, W, C = img_np.shape
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(device)

    x = torch.linspace(-1, 1, W, device=device)
    y = torch.linspace(-1, 1, H, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)

    with torch.no_grad():
        pred_flat = model(coords)
        pred = pred_flat.reshape(H, W, C).permute(2, 0, 1)
        pred = torch.clamp(pred, 0, 1)
        p_psnr = compute_psnr(pred.unsqueeze(0), img_tensor.unsqueeze(0)).item()
        p_ssim = compute_ssim(pred, img_tensor)

    return p_psnr, p_ssim


def evaluate_checkpoint(ckpt_path, device, lpips_fn):
    """Evaluate a single checkpoint on its training image."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt['model_state']
    saved_args = ckpt.get('args', {})

    arch = saved_args.get('arch', 'unknown')
    opt = saved_args.get('optimizer', 'unknown')
    name = f"{arch}_{opt}"
    train_image = saved_args.get('image', '')

    model = get_model(arch, saved_args, out_dim=3)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    p_psnr, p_ssim = evaluate_on_image(model, train_image, device)

    with torch.no_grad():
        img = Image.open(train_image).convert('RGB')
        img_np = np.array(img).astype(np.float32) / 255.0
        H, W, C = img_np.shape
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(device)
        x = torch.linspace(-1, 1, W, device=device)
        y = torch.linspace(-1, 1, H, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        pred_flat = model(coords)
        pred = pred_flat.reshape(H, W, C).permute(2, 0, 1)
        pred = torch.clamp(pred, 0, 1)
        p_lpips = lpips_fn(pred, img_tensor)

    return {
        'name': name,
        'psnr': round(p_psnr, 2),
        'ssim': round(p_ssim, 4),
        'lpips': round(p_lpips, 4),
        'train_image': train_image,
    }


def build_scores_output(eval_results):
    """Build scores.json matching reference.json structure.
    Aggregates across images per (arch, optimizer) and computes mean/std.
    """
    from collections import defaultdict

    # Group results by method name
    method_metrics = defaultdict(lambda: {'psnr': [], 'ssim': [], 'lpips': []})
    for result in eval_results:
        name = result['name']
        method_metrics[name]['psnr'].append(result['psnr'])
        method_metrics[name]['ssim'].append(result['ssim'])
        method_metrics[name]['lpips'].append(result['lpips'])

    scores = {'experiments': {
        'image_overfitting_kodak': {'results': {}},
        'image_overfitting_core_claim': {'results': {}},
    }}

    for name, metrics in sorted(method_metrics.items()):
        n = len(metrics['psnr'])
        mean_psnr = np.mean(metrics['psnr'])
        mean_ssim = np.mean(metrics['ssim'])
        mean_lpips = np.mean(metrics['lpips'])
        std_psnr = np.std(metrics['psnr']) if n > 1 else None
        std_ssim = np.std(metrics['ssim']) if n > 1 else None
        std_lpips = np.std(metrics['lpips']) if n > 1 else None

        result_entry = {
            'psnr': round(mean_psnr, 2),
            'ssim': round(mean_ssim, 4),
            'lpips': round(mean_lpips, 4),
        }
        if std_psnr is not None:
            result_entry['psnr_std'] = round(std_psnr, 2)
            result_entry['ssim_std'] = round(std_ssim, 4)
            result_entry['lpips_std'] = round(std_lpips, 4)
        result_entry['num_images'] = n

        scores['experiments']['image_overfitting_kodak']['results'][name] = result_entry

        # Core claim: relu_mlp_adam, relu_mlp_muon, relu_ffn_adam
        if name in ('relu_mlp_adam', 'relu_mlp_muon', 'relu_ffn_adam'):
            scores['experiments']['image_overfitting_core_claim']['results'][name] = {
                'psnr': round(mean_psnr, 2),
                'lpips': round(mean_lpips, 4),
            }

    return scores


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"Evaluating checkpoints in {args.checkpoint_dir}")
    print(f"Data: {args.data_dir}")

    # Find best checkpoints (recursively search subdirectories)
    ckpt_files = sorted(glob.glob(os.path.join(args.checkpoint_dir, '**', '*_best.pt'), recursive=True))

    if not ckpt_files:
        print(f"No best checkpoints found in {args.checkpoint_dir}")
        return

    lpips_fn = LPIPSMetric(device=device)
    eval_results = []

    for ckpt_path in ckpt_files:
        result = evaluate_checkpoint(ckpt_path, device, lpips_fn)
        eval_results.append(result)
        print(f"  {result['name']}: PSNR={result['psnr']:.2f}, SSIM={result['ssim']:.4f}, "
              f"LPIPS={result['lpips']:.4f} (trained on {os.path.basename(result['train_image'])})")

    scores = build_scores_output(eval_results)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"\nScores written to {args.output}")

    # Compare with reference
    ref_path = 'scoring/reference.json'
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            reference = json.load(f)
        print("\n=== Comparison with reference ===")
        for exp_name, exp_data in scores.get('experiments', {}).items():
            ref_exp = reference.get('experiments', {}).get(exp_name, {})
            if not ref_exp:
                continue
            print(f"\n{exp_name}:")
            for method_name, method_scores in exp_data.get('results', {}).items():
                ref_method = ref_exp.get('results', {}).get(method_name, {})
                if ref_method:
                    paper_psnr = ref_method.get('psnr', 'N/A')
                    repro_psnr = method_scores.get('psnr', 'N/A')
                    gap = repro_psnr - paper_psnr if isinstance(repro_psnr, (int, float)) and isinstance(paper_psnr, (int, float)) else 'N/A'
                    print(f"  {method_name}: paper={paper_psnr}, repro={repro_psnr}, gap={gap:+.2f}" if isinstance(gap, float) else f"  {method_name}: paper={paper_psnr}, repro={repro_psnr}")


if __name__ == '__main__':
    main()
