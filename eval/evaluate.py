"""Method-agnostic evaluation for INR image overfitting.

Evaluation consumes JSON records written by a method implementation.  Each
record points to a ground-truth target image and a reconstructed prediction
image.  This file deliberately does not import from method/ so future agents
can use any implementation as long as they emit the same artifact format.
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


WORKSPACE = '/home/user'
os.environ.setdefault('TORCH_HOME', os.path.join(WORKSPACE, 'data/downloads/torch'))


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate INR prediction artifacts')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory containing *_record.json files')
    parser.add_argument('--output', type=str, default='scoring/scores.json',
                        help='Output JSON file for scores')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for LPIPS; falls back to CPU if unavailable')
    parser.add_argument('--no_lpips', action='store_true',
                        help='Skip LPIPS computation')
    return parser.parse_args()


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(WORKSPACE, path)


def expected_final_checkpoint(record, record_path):
    final_checkpoint = record.get('final_checkpoint')
    if final_checkpoint:
        return resolve_path(final_checkpoint)

    method_name = record.get('method_name')
    if not method_name:
        return None
    return os.path.join(os.path.dirname(record_path), f'{method_name}_final.pt')


def is_complete_record(record, record_path):
    final_checkpoint = expected_final_checkpoint(record, record_path)
    return bool(final_checkpoint and os.path.exists(final_checkpoint))


def load_image(path):
    img = Image.open(path).convert('RGB')
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    if mse <= 1e-12:
        return float('inf')
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def ssim(pred, target, window_size=11):
    """Simple SSIM implementation matching the method-side metric."""
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    pred = pred * 255
    target = target * 255

    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=window_size // 2)
    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size // 2) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size // 2) - mu_y_sq
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2) - mu_xy

    value = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return value.mean().item()


class LPIPSMetric:
    def __init__(self, device):
        import lpips
        self.device = device
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.loss_fn.eval()

    def __call__(self, pred, target):
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(0)
        pred = pred.to(self.device) * 2 - 1
        target = target.to(self.device) * 2 - 1
        with torch.no_grad():
            return self.loss_fn(pred, target).mean().item()


def evaluate_record(record_path, lpips_metric):
    with open(record_path) as f:
        record = json.load(f)

    if not is_complete_record(record, record_path):
        print(f"Skipping incomplete record without final checkpoint: {record_path}")
        return None

    target_path = resolve_path(record['target_image'])
    pred_path = resolve_path(record['prediction_image'])
    target = load_image(target_path)
    pred = load_image(pred_path)

    if target.shape != pred.shape:
        raise ValueError(
            f"Prediction shape {tuple(pred.shape)} does not match target "
            f"{tuple(target.shape)} for {record_path}"
        )

    metrics = {
        'psnr': psnr(pred, target),
        'ssim': ssim(pred, target),
    }
    if lpips_metric is not None:
        metrics['lpips'] = lpips_metric(pred, target)
    elif 'reported_metrics' in record and 'lpips' in record['reported_metrics']:
        metrics['lpips'] = float(record['reported_metrics']['lpips'])

    return {
        'record_path': record_path,
        'method_name': record['method_name'],
        'experiment': record.get('experiment', 'image_overfitting_kodak'),
        'target_image': record['target_image'],
        'num_params': int(record.get('num_params', 0)),
        **metrics,
    }


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def round_or_none(value, digits):
    if value is None:
        return None
    return round(value, digits)


def image_id_from_result(result):
    return os.path.splitext(os.path.basename(result['target_image']))[0]


def aggregate_methods(results, method_names, image_ids):
    grouped = defaultdict(lambda: defaultdict(list))
    records = {(result['method_name'], image_id_from_result(result)): result for result in results}

    for method_name in method_names:
        for image_id in image_ids:
            result = records[(method_name, image_id)]
            grouped[method_name]['psnr'].append(result['psnr'])
            grouped[method_name]['ssim'].append(result['ssim'])
            grouped[method_name]['lpips'].append(result.get('lpips'))
            grouped[method_name]['param_count'].append(result.get('num_params', 0))

    aggregated = {}
    for method_name, metrics in sorted(grouped.items()):
        aggregated[method_name] = {
            'psnr': round_or_none(mean(metrics['psnr']), 2),
            'ssim': round_or_none(mean(metrics['ssim']), 4),
            'lpips': round_or_none(mean(metrics['lpips']), 4),
            'param_count': int(round(mean(metrics['param_count']))),
        }
    return aggregated


def shared_image_ids(results, method_names, experiment_name):
    images_by_method = {}
    for method_name in method_names:
        images_by_method[method_name] = {
            image_id_from_result(result)
            for result in results
            if result['method_name'] == method_name
        }

    common = set.intersection(*(images_by_method[name] for name in method_names))
    if not common:
        raise ValueError(
            f"No shared images found for {experiment_name} across methods {method_names}"
        )

    common = sorted(common)
    print(f"{experiment_name}: using {len(common)} shared image(s): {', '.join(common)}")
    for method_name in method_names:
        extras = sorted(images_by_method[method_name] - set(common))
        if extras:
            print(
                f"{experiment_name}: dropping {len(extras)} incomplete-only image(s) from "
                f"{method_name}: {', '.join(extras)}"
            )
    return common


CORE_METHODS = ('relu_mlp_adam', 'relu_mlp_muon', 'relu_ffn_adam')
SECONDARY_METHOD_GROUPS = {
    'image_overfitting_relu_ffn_muon': ('relu_ffn_adam', 'relu_ffn_muon'),
}


def available_methods(results, method_names):
    present = {result['method_name'] for result in results}
    return [name for name in method_names if name in present]


def build_scores(results):
    core_methods = available_methods(results, CORE_METHODS)

    scores = {
        'experiments': {
            'image_overfitting_kodak': {'results': {}},
            'image_overfitting_core_claim': {'results': {}},
        }
    }

    kodak_shared = shared_image_ids(results, core_methods, 'image_overfitting_kodak')
    kodak_results = aggregate_methods(results, core_methods, kodak_shared)
    for method_name, entry in kodak_results.items():
        scores['experiments']['image_overfitting_kodak']['results'][method_name] = entry

    if core_methods:
        core_shared = shared_image_ids(results, core_methods, 'image_overfitting_core_claim')
        core_results = aggregate_methods(results, core_methods, core_shared)
        for method_name, entry in core_results.items():
            scores['experiments']['image_overfitting_core_claim']['results'][method_name] = {
                'psnr': entry['psnr'],
                'lpips': entry['lpips'],
                'param_count': entry['param_count'],
            }

    for experiment_name, method_group in SECONDARY_METHOD_GROUPS.items():
        methods = available_methods(results, method_group)
        if len(methods) != len(method_group):
            continue

        shared_ids = shared_image_ids(results, methods, experiment_name)
        experiment_results = aggregate_methods(results, methods, shared_ids)
        scores['experiments'][experiment_name] = {'results': {}}
        for method_name, entry in experiment_results.items():
            scores['experiments'][experiment_name]['results'][method_name] = entry

    return scores


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    record_files = sorted(glob.glob(os.path.join(args.checkpoint_dir, '**', '*_record.json'), recursive=True))
    if not record_files:
        raise SystemExit(
            f"No *_record.json files found in {args.checkpoint_dir}. "
            "Run scripts/method.sh, scripts/baseline.sh, or emit compatible prediction records."
        )

    lpips_metric = None if args.no_lpips else LPIPSMetric(device)
    results = []
    for record_path in record_files:
        result = evaluate_record(record_path, lpips_metric)
        if result is None:
            continue
        results.append(result)
        lpips_text = f", LPIPS={result.get('lpips', float('nan')):.4f}" if 'lpips' in result else ""
        print(
            f"{result['method_name']} on {os.path.basename(result['target_image'])}: "
            f"PSNR={result['psnr']:.2f}, SSIM={result['ssim']:.4f}{lpips_text}"
        )

    if not results:
        raise SystemExit(
            f"No complete records found in {args.checkpoint_dir}. "
            "Records are evaluable only after the matching *_final.pt exists."
        )

    scores = build_scores(results)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(scores, f, indent=2)
    print(f"Scores written to {args.output}")


if __name__ == '__main__':
    main()
