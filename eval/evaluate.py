"""
Evaluation script for INR experiments.
Evaluates trained checkpoints and computes PSNR, SSIM, LPIPS metrics.
Outputs scores in the format expected by reference.json experiments.
"""
import torch
import numpy as np
import argparse
import json
import os
import glob
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, '/home/user')
from method.inr import create_model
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
    return parser.parse_args()


def evaluate_checkpoint(ckpt_path, data_dir, device):
    """Evaluate a single checkpoint on all images in data_dir."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt['model_state']
    args = ckpt.get('args', {})
    arch = args.get('arch', 'unknown')
    optimizer = args.get('optimizer', 'unknown')
    name = f"{arch}_{optimizer}"

    # Standard Kodak size
    img_w = 512
    img_h = 768
    channels = 3

    # Create model
    from method.inr import ARCHITECTURES
    model = create_model(arch, out_dim=channels)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    # LPIPS metric
    lpips_metric = LPIPSMetric(device=device)

    # Evaluate on all images
    image_files = sorted(glob.glob(os.path.join(data_dir, 'kodim*.png')))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(data_dir, '*.png')))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(data_dir, '*.jpg')))

    psnr_list, ssim_list, lpips_list = [], [], []

    for img_path in tqdm(image_files, desc=f"Evaluating {name}"):
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img).astype(np.float32) / 255.0

        # Handle different sizes - resize to standard
        if img_np.shape[0] != img_h or img_np.shape[1] != img_w:
            img_pil = img.resize((img_w, img_h), Image.LANCZOS)
            img_np = np.array(img_pil).astype(np.float32) / 255.0

        H, W = img_np.shape[:2]
        C = img_np.shape[2] if img_np.ndim == 3 else 1
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)

        # Generate coordinates
        x = torch.linspace(-1, 1, W)
        y = torch.linspace(-1, 1, H)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)

        with torch.no_grad():
            pred = model(coords.to(device))
            pred = pred.reshape(H, W, C)
            pred = pred.permute(2, 0, 1)
            pred = torch.clamp(pred, 0, 1)

            gt = img_tensor.to(device)
            from method.metrics import psnr, ssim
            psnr_val = psnr(pred.unsqueeze(0), gt.unsqueeze(0)).item()
            ssim_val = ssim(pred, gt)
            lpips_val = lpips_metric(pred, gt)

        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
        lpips_list.append(lpips_val)

    mean_psnr = np.mean(psnr_list)
    std_psnr = np.std(psnr_list)
    mean_ssim = np.mean(ssim_list)
    std_ssim = np.std(ssim_list)
    mean_lpips = np.mean(lpips_list)
    std_lpips = np.std(lpips_list)

    return {
        'name': name,
        'psnr': round(mean_psnr, 2),
        'psnr_std': round(std_psnr, 2),
        'ssim': round(mean_ssim, 4),
        'ssim_std': round(std_ssim, 4),
        'lpips': round(mean_lpips, 4),
        'lpips_std': round(std_lpips, 4),
        'num_images': len(psnr_list),
    }


def build_scores_output(eval_results):
    """
    Build scores.json matching reference.json structure.
    Maps evaluated methods to their experiment categories.
    """
    # Map method names to their experiment
    def get_experiment(name):
        # Image overfitting experiments
        if any(a in name for a in ['relu_mlp', 'relu_ffn', 'gaussian_mlp', 'gaussian_ffn', 'siren', 'wire', 'finer']):
            return 'image_overfitting_kodak'
        return 'other'

    scores = {'experiments': {}}

    for result in eval_results:
        name = result['name']
        exp = get_experiment(name)

        if exp not in scores['experiments']:
            scores['experiments'][exp] = {'results': {}}

        # Add to experiment results
        scores['experiments'][exp]['results'][name] = {
            'psnr': result['psnr'],
            'psnr_std': result['psnr_std'],
            'ssim': result['ssim'],
            'ssim_std': result['ssim_std'],
            'lpips': result['lpips'],
            'lpips_std': result['lpips_std'],
        }

    return scores


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"Evaluating checkpoints in {args.checkpoint_dir}")
    print(f"Data: {args.data_dir}")

    # Find best checkpoints per method (skip final checkpoints, only use best)
    ckpt_files = sorted(glob.glob(os.path.join(args.checkpoint_dir, '*_best.pt')))

    if not ckpt_files:
        print(f"No checkpoints found in {args.checkpoint_dir}")
        return

    eval_results = []

    for ckpt_path in ckpt_files:
        result = evaluate_checkpoint(ckpt_path, args.data_dir, device)
        eval_results.append(result)

        print(f"  {result['name']}: PSNR={result['psnr']:.2f}±{result['psnr_std']:.2f}, "
              f"SSIM={result['ssim']:.4f}±{result['ssim_std']:.4f}, "
              f"LPIPS={result['lpips']:.4f}±{result['lpips_std']:.4f}")

    # Build output matching reference.json format
    scores = build_scores_output(eval_results)

    # Write scores
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(scores, f, indent=2)

    print(f"\nScores written to {args.output}")

    # Also print comparison with reference if available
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
