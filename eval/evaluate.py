"""All-24-image reproduction table (scoring/scores.json).

Scores every method on disk, baselines included, on all 24 Kodak images with
the same artifact contract, renderer and metrics as the train/test slices (the
building blocks come from eval/train/evaluate.py).  This table is the
reproduction of the paper's Table 1 rows; it is not ranked.

With --freeze_baselines it also writes the per-image numbers of the baseline
rows (relu_mlp_adam, relu_ffn_adam) to eval/train/baselines.json and
eval/test/baselines.json.  Those frozen numbers are the baselines the train and
hidden test slices report; nothing a later attempt writes can change them.
"""
import argparse
import json
import os
import sys
import traceback

from eval.train import evaluate as engine

ALL_IDS = [f'kodim{i:02d}' for i in range(1, 25)]
TEST_PROTOCOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test', 'protocol.json')


def row_architecture(records, row):
    archs = {r.get('architecture') for (m, _), recs in records.items() if m == row for r in recs}
    archs.discard(None)
    if len(archs) != 1:
        return None
    arch = archs.pop()
    return arch if arch in engine.ARCHITECTURES else None


def main():
    parser = argparse.ArgumentParser(description='Score all 24 Kodak images for every method on disk')
    parser.add_argument('--checkpoint_dir', default='checkpoints')
    parser.add_argument('--output', default='scoring/scores.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--freeze_baselines', action='store_true',
                        help='Write the baseline rows per-image numbers to eval/{train,test}/baselines.json')
    args = parser.parse_args()

    device = engine.pick_device(args.device)
    records = engine.discover_records(engine.resolve_path(args.checkpoint_dir), ALL_IDS)
    targets = engine.load_targets(ALL_IDS)
    lpips_metric = engine.LPIPSMetric(device)
    protocol = engine.PROTOCOL
    methods = sorted({m for (m, _) in records})

    scores = {'slice': 'all24', 'experiments': {}}
    per_image_all = {}
    for exp_name, spec in protocol['experiments'].items():
        entry = {'results': {}, 'checks': {}}
        rows = [m for m in methods if row_architecture(records, m) == spec['architecture']]
        rows += [b for b in spec['baselines'] if b in methods and b not in rows]
        for row in rows:
            arch = row_architecture(records, row)
            if arch is None:
                continue
            means, per_image, check = engine.score_row(row, arch, records, targets, device, lpips_metric, ALL_IDS)
            entry['results'][row] = means
            entry['checks'][row] = check
            per_image_all[row] = per_image
            print(f'all24 {exp_name} {row}: ' + ', '.join(f'{k}={v}' for k, v in means.items()))
        scores['experiments'][exp_name] = entry
    engine.write_json(engine.resolve_path(args.output), scores)
    print(f'all-24 scores written to {args.output}')

    if args.freeze_baselines:
        with open(TEST_PROTOCOL) as f:
            test_ids = json.load(f)['image_ids']
        slices = {'train': engine.IMAGE_IDS, 'test': test_ids}
        for slice_name, ids in slices.items():
            payload = {
                'description': (f'Frozen per-image scores of the baseline rows on the {slice_name} slice, '
                                'computed once from the gym\'s own baseline fits with the slice\'s '
                                'renderer and metrics. Context only: reported outside results, never ranked.'),
                'per_image': {},
            }
            for row in protocol['reserved_rows']:
                if row not in per_image_all:
                    raise SystemExit(f'cannot freeze baselines: no records for {row}')
                failed = [i for i in ids if per_image_all[row][i] == engine.worst_metrics()]
                if failed:
                    raise SystemExit(f'cannot freeze baselines: {row} failed on {failed}')
                payload['per_image'][row] = {
                    i: {n: round(v, 8) for n, v in per_image_all[row][i].items()} for i in ids}
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), slice_name, 'baselines.json')
            engine.write_json(path, payload)
            print(f'froze baselines for {slice_name} -> {path}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
