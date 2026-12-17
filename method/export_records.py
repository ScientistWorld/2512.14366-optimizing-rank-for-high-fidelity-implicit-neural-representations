"""Convert legacy (format 1) prediction records to the format-2 artifact contract.

Format 1 records pointed the evaluator at a saved PNG.  Format 2 records point
at the fitted weights (a plain state dict), which the evaluator renders itself.
This converter is for fits that finished before method.train wrote format 2:
for every completed format-1 record (a ``<method>_final.pt`` sits next to it)
it saves the best snapshot's state dict as ``<method>_weights.pt`` and rewrites
the record.  The weights are exactly the ones the format-1 PNG was rendered
from, so no training is repeated.

Usage: python3 -m method.export_records --checkpoint_dir checkpoints/core_fullbatch_beta09
"""
import argparse
import glob
import json
import os

import torch


def relpath(path):
    path = os.path.abspath(path)
    try:
        return os.path.relpath(path, '/home/user')
    except ValueError:
        return path


def resolve(path):
    return path if os.path.isabs(path) else os.path.join('/home/user', path)


def convert(record_path, dry_run=False):
    with open(record_path) as f:
        record = json.load(f)
    if record.get('format_version') == 2:
        return 'already format 2'
    method = record['method_name']
    folder = os.path.dirname(record_path)
    final = os.path.join(folder, f'{method}_final.pt')
    if not os.path.exists(final):
        return 'incomplete (no final checkpoint); left unchanged'
    best = resolve(record.get('checkpoint') or os.path.join(folder, f'{method}_best.pt'))
    blob = torch.load(best, map_location='cpu', weights_only=False)
    state = blob['model_state'] if isinstance(blob, dict) and 'model_state' in blob else blob
    state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    weights = os.path.join(folder, f'{method}_weights.pt')
    image_id = os.path.splitext(os.path.basename(record['target_image']))[0]
    new = {
        'format_version': 2,
        'method_name': method,
        'image_id': image_id,
        'architecture': record['architecture'],
        'weights': relpath(weights),
        'optimizer': record.get('optimizer'),
        'num_params': int(sum(v.numel() for v in state.values())),
        'best_epoch': record.get('best_epoch'),
        'completed_epochs': record.get('completed_epochs', record.get('training_args', {}).get('epochs')),
        'elapsed_sec': record.get('elapsed_sec'),
        'preview_png': record.get('prediction_image'),
        'reported_metrics': record.get('reported_metrics', {}),
        'training_args': record.get('training_args', {}),
        'converted_from': 'format 1 (best snapshot of the same run)',
    }
    if not dry_run:
        torch.save(state, weights)
        tmp = record_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(new, f, indent=2)
        os.replace(tmp, record_path)
    return f'converted ({image_id}, {method}, best epoch {record.get("best_epoch")})'


def main():
    parser = argparse.ArgumentParser(description='Convert format-1 records to format 2')
    parser.add_argument('--checkpoint_dir', required=True)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.checkpoint_dir, '**', '*_record.json'), recursive=True))
    for path in paths:
        print(f'{path}: {convert(path, args.dry_run)}')


if __name__ == '__main__':
    main()
