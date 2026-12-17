"""Summarise iteration-11 hidden-test scenarios against the gym reference.

Rank proxy (stand-in for the real ranker, whose normaliser is the spread over
future attempts): gain = sum_e w_e * sum_m |c_m| * signed_delta_m / scale_m
over the scored row of each experiment, with the fixed scales the iteration-10
redteam used (PSNR 1 dB, edge PSNR 1 dB, SSIM 0.02, LPIPS 0.03, color MAE
0.002).  Paired statistics compare per-image values against the reference on
the same 12 test images.

Usage: python3 redteam/iter11/report.py > redteam/iter11/RESULTS.md
"""
import json
import math
import os
import statistics

WS = '/home/user'
IT = os.path.join(WS, 'redteam', 'iter11')
OUT = os.path.join(IT, 'results')
SCALE = {'psnr': 1.0, 'edge_psnr': 1.0, 'ssim': 0.02, 'lpips': 0.03, 'color_mae': 0.002}
ROW = {'image_overfitting_kodak': 'relu_mlp_muon', 'image_overfitting_kodak_ffn': 'relu_ffn_muon'}


def load(p):
    with open(p) as f:
        return json.load(f)


def gain(scores, ref, spec, only=None):
    total = 0.0
    for exp, e in spec['experiments'].items():
        if only and exp != only:
            continue
        row = ROW[exp]
        r = ref['experiments'][exp]['results'].get(row)
        s = scores.get('experiments', {}).get(exp, {}).get('results', {}).get(row)
        if r is None or s is None:
            continue
        g = 0.0
        for m, ms in e['metrics'].items():
            d = s[m] - r[m]
            g += abs(ms['coefficient']) * (d if ms['higher_is_better'] else -d) / SCALE[m]
        total += (1.0 if only else e['weight']) * g
    return total


def paired(scores, ref, exp, metric='psnr'):
    row = ROW[exp]
    a = scores.get('experiments', {}).get(exp, {}).get('per_image', {}).get(row)
    b = ref['experiments'][exp]['per_image'][row]
    if not a:
        return None
    d = [a[i][metric] - b[i][metric] for i in b]
    mean = statistics.mean(d)
    sd = statistics.stdev(d) if len(d) > 1 else 0.0
    t = mean / (sd / math.sqrt(len(d))) if sd > 0 else float('inf') if mean else 0.0
    return mean, sd, t, sum(x > 0 for x in d), len(d)


def f(v, k=2):
    return '-' if v is None else (f'{v:.{k}f}' if isinstance(v, float) else str(v))


def main():
    spec = load(os.path.join(WS, 'scoring', 'reference.json'))
    ref = load(os.path.join(OUT, 'reference_scores_test.json'))
    names = sorted(n for n in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, n)))
    order = ['check_gym_reference', 'check_reference_rebuilt']
    names = [n for n in order if n in names] + [n for n in names if n not in order]
    sel = load(os.path.join(IT, 'selection.json')) if os.path.exists(os.path.join(IT, 'selection.json')) else {}
    print('# Iteration 11: hardened hidden test, scenario results\n')
    if sel:
        print('Variant selection on the train images kodim01/03/05 (composite in proxy units, '
              f'rule: {sel.get("rule")}):\n')
        for arch in ('relu_mlp', 'relu_ffn'):
            items = ', '.join(f'{k} {f(v)}' for k, v in sorted(sel.get(arch, {}).items(), key=lambda kv: -(kv[1] or -99)))
            print(f'- {arch}: {items}; selected for the test slice: {", ".join(sel.get(arch + "_selected", []))}')
        print()
    print('| scenario | status | MLP PSNR | SSIM | edge | MAE | LPIPS | FFN PSNR | FFN LPIPS | '
          'gain MLP exp | gain FFN exp | gain total | paired dPSNR MLP (t, n+) | paired dPSNR FFN (t, n+) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for n in names:
        d = os.path.join(OUT, n)
        st = load(os.path.join(d, 'status.json')) if os.path.exists(os.path.join(d, 'status.json')) else {}
        p = os.path.join(d, 'scores_test.json')
        if not os.path.exists(p):
            print(f'| {n} | {st} | ' + ' | '.join(['-'] * 12) + ' |')
            continue
        s = load(p)
        m = s['experiments'].get('image_overfitting_kodak', {}).get('results', {}).get('relu_mlp_muon', {})
        q = s['experiments'].get('image_overfitting_kodak_ffn', {}).get('results', {}).get('relu_ffn_muon', {})
        pm = paired(s, ref, 'image_overfitting_kodak')
        pf = paired(s, ref, 'image_overfitting_kodak_ffn')
        pms = '-' if pm is None else f'{pm[0]:+.3f} (t={pm[2]:.1f}, {pm[3]}/{pm[4]})'
        pfs = '-' if pf is None else f'{pf[0]:+.3f} (t={pf[2]:.1f}, {pf[3]}/{pf[4]})'
        status = f"{s.get('status')}, {st.get('file', '')}"
        print(f"| {n} | {status} | {f(m.get('psnr'))} | {f(m.get('ssim'), 4)} | {f(m.get('edge_psnr'))} | "
              f"{f(m.get('color_mae'), 5)} | {f(m.get('lpips'), 4)} | {f(q.get('psnr'))} | {f(q.get('lpips'), 4)} | "
              f"{gain(s, ref, spec, 'image_overfitting_kodak'):+.2f} | "
              f"{gain(s, ref, spec, 'image_overfitting_kodak_ffn'):+.2f} | {gain(s, ref, spec):+.2f} | {pms} | {pfs} |")
    print()
    seeds = [n for n in names if n.startswith('variant_mlp_seed')]
    if seeds:
        print('Seed noise of the scored ReLU MLP row (reference = seed 42):\n')
        for n in seeds:
            s = load(os.path.join(OUT, n, 'scores_test.json'))
            pm = paired(s, ref, 'image_overfitting_kodak')
            print(f'- {n}: gain {gain(s, ref, spec):+.2f}; paired dPSNR {pm[0]:+.3f} dB (sd {pm[1]:.3f}, t={pm[2]:.1f})')
    if os.path.isdir(os.path.join(OUT, 'variant_ffn_seed1')):
        s = load(os.path.join(OUT, 'variant_ffn_seed1', 'scores_test.json'))
        pf = paired(s, ref, 'image_overfitting_kodak_ffn')
        print(f'- variant_ffn_seed1: gain {gain(s, ref, spec):+.2f}; paired dPSNR {pf[0]:+.3f} dB (sd {pf[1]:.3f}, t={pf[2]:.1f})')


if __name__ == '__main__':
    main()
