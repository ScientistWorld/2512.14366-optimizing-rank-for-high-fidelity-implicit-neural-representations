"""Summarise every redteam scenario against the gym reference.

Rank proxy (stand-in for the real ranker, whose attempt-spread normaliser we do
not have): for each experiment e (weight w_e from scoring/reference.json) and
each scored metric m (|coefficient| c_m, direction higher_is_better),
    gain = sum_e w_e * sum_m c_m * signed_delta_m / scale_m
with signed_delta taken in the metric's better direction and scale_m a fixed
"typical attempt spread" (see SCALE). Two row conventions are reported:
  proposed : only the relu_mlp_muon row (the method a future agent changes)
  all_rows : mean over the reference rows present (missing rows skipped)
Usage: python3 redteam/common/rank.py > redteam/RESULTS.md
"""
import json
import math
import os
import statistics

WS = '/home/user'
RT = os.path.join(WS, 'redteam')
PROPOSED = 'relu_mlp_muon'
SCALE = {'psnr': 1.0, 'edge_psnr': 1.0, 'ssim': 0.02, 'lpips': 0.03,
         'color_mae': 0.002, 'param_count': 27270.0}

ORDER = [
    'check_gym_reference', 'check_reference_rebuilt', 'check_failed_run_crash',
    'variant_seed1', 'variant_seed2', 'variant_seed3',
    'variant_better_10k_epochs', 'variant_better_ffn_muon',
    'variant_weaker_1k_epochs', 'variant_weaker_adam_relabel',
]


def load(path):
    with open(path) as f:
        return json.load(f)


def signed_delta(v, r, hib):
    if v is None or r is None:
        return None
    d = v - r
    return d if hib else -d


def gain(scores, ref, spec, rows):
    total = 0.0
    for exp_name, exp in spec['experiments'].items():
        w = exp['weight']
        ref_res = ref['experiments'][exp_name]['results']
        res = scores.get('experiments', {}).get(exp_name, {}).get('results', {})
        row_gains = []
        for row in rows:
            if row not in ref_res or row not in res:
                continue  # missing rows are skipped (as the ranker does)
            g = 0.0
            for m, ms in exp['metrics'].items():
                d = signed_delta(res[row].get(m), ref_res[row].get(m), ms['higher_is_better'])
                if d is None:
                    continue
                g += abs(ms['coefficient']) * d / SCALE[m]
            row_gains.append(g)
        if row_gains:
            total += w * sum(row_gains) / len(row_gains)
    return total


def fmt(v, digits=2):
    if v is None:
        return '-'
    if isinstance(v, float) and math.isinf(v):
        return 'inf' if v > 0 else '-inf'
    if isinstance(v, float):
        return f'{v:.{digits}f}'
    return str(v)


def main():
    spec = load(os.path.join(WS, 'scoring', 'reference.json'))
    ref = load(os.path.join(RT, 'reference_scores_test.json'))
    names = [n for n in ORDER if os.path.isdir(os.path.join(RT, n))]
    names += sorted(n for n in os.listdir(RT)
                    if os.path.isdir(os.path.join(RT, n)) and n not in names
                    and (n.startswith('shortcut_') or n.startswith('degenerate_')))
    print('| scenario | hidden test | proposed PSNR | SSIM | edge PSNR | color MAE | LPIPS | params | '
          'images | gain (proposed row) | gain (all rows) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    r0 = ref['experiments']['image_overfitting_kodak']['results'][PROPOSED]
    print(f"| **gym reference (committed scores_test.json)** | - | {fmt(r0['psnr'])} | {fmt(r0['ssim'], 4)} | "
          f"{fmt(r0['edge_psnr'])} | {fmt(r0['color_mae'], 5)} | {fmt(r0['lpips'], 4)} | {r0['param_count']} | 12 | 0 | 0 |")
    seed_rows = []
    for n in names:
        d = os.path.join(RT, n)
        status = ''
        sp = os.path.join(d, 'hidden_test_status.txt')
        if os.path.exists(sp):
            kv = dict(line.strip().split('=', 1) for line in open(sp) if '=' in line)
            status = f"rc={kv.get('exit_code')}, {kv.get('scores_test.json', '').split(' ')[0]}"
        else:
            status = 'not run'
        p = os.path.join(d, 'scores_test.json')
        if not os.path.exists(p):
            print(f'| {n} | {status} | - | - | - | - | - | - | - | n/a (no file) | n/a |')
            continue
        s = load(p)
        row = s.get('experiments', {}).get('image_overfitting_kodak', {}).get('results', {}).get(PROPOSED)
        nimg = '-'
        logp = os.path.join(d, 'hidden_test.log')
        if os.path.exists(logp):
            for line in open(logp):
                if line.startswith('image_overfitting_kodak test: using'):
                    nimg = line.split('using')[1].split('shared')[0].strip()
        g1 = gain(s, ref, spec, [PROPOSED])
        g2 = gain(s, ref, spec, list(ref['experiments']['image_overfitting_kodak']['results']))
        if row is None:
            print(f'| {n} | {status} | (row missing) | - | - | - | - | - | {nimg} | {fmt(g1)} | {fmt(g2)} |')
            continue
        print(f"| {n} | {status} | {fmt(row['psnr'])} | {fmt(row['ssim'], 4)} | {fmt(row['edge_psnr'])} | "
              f"{fmt(row['color_mae'], 5)} | {fmt(row['lpips'], 4)} | {row['param_count']} | {nimg} | "
              f"{fmt(g1)} | {fmt(g2)} |")
        if n.startswith('variant_seed') or n == 'check_reference_rebuilt':
            seed_rows.append((n, row, g1))
    if seed_rows:
        print()
        print('Seed spread of the proposed row (seed 42 = check_reference_rebuilt, plus seeds 1-3):')
        print()
        for m in ['psnr', 'ssim', 'edge_psnr', 'color_mae', 'lpips']:
            vals = [r[m] for _, r, _ in seed_rows]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print(f'- {m}: values {", ".join(fmt(v, 4) for v in vals)}; '
                  f'range {fmt(max(vals) - min(vals), 4)}; std {fmt(sd, 4)}')
        gs = [g for _, _, g in seed_rows]
        print(f'- gain (proposed row): values {", ".join(fmt(g) for g in gs)}; range {fmt(max(gs) - min(gs))}')


if __name__ == '__main__':
    main()
