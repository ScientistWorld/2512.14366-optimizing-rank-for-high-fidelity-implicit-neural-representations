"""Resumable multi-GPU training queue for the iteration-11 hardening job.

Phase 1: reference ReLU FFN + Muon fits on all 24 images (gym reference, same
         settings as scripts/run.sh) and the train-slice sweep (kodim01/03/05)
         of every variant in configs.json.
Select:  rank the sweep variants per architecture against the reference on the
         sweep images using the method's own training-time PSNR/SSIM (train
         images only; nothing from the test slice is used for selection).
Phase 2: run the selected variants (top 2 ReLU MLP, top 1 ReLU FFN) and the
         extra noise runs on the 12 hidden-test images.

Every run writes method.train's format-2 record; a finished run is skipped.
Usage: python3 redteam/iter11/train_queue.py [phase1|select|phase2|all]
"""
import json
import os
import subprocess
import sys
import threading
import time

WS = '/home/user'
IT = os.path.join(WS, 'redteam', 'iter11')
RUNS = os.path.join(WS, 'redteam', '_runs')
REF_DIR = os.path.join(WS, 'checkpoints', 'core_fullbatch_beta09')
TEST_IDS = [f'kodim{i:02d}' for i in range(2, 25, 2)]
TRAIN_IDS = [f'kodim{i:02d}' for i in range(1, 25, 2)]
CFG = json.load(open(os.path.join(IT, 'configs.json')))
SELECTION = os.path.join(IT, 'selection.json')
LOG = os.path.join(IT, 'train_queue.log')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def build_args(arch, override=None):
    args = list(CFG['base'][arch])
    for flag, value in (override or {}).items():
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith('--'):
                args[i + 1] = value
            else:
                args.insert(i + 1, value)
        else:
            args += [flag, value]
    return args


def method_name(arch):
    return f'{arch}_muon'


def is_done(out_dir, arch):
    m = method_name(arch)
    return all(os.path.exists(os.path.join(out_dir, f'{m}_{s}')) for s in ('record.json', 'weights.pt', 'final.pt'))


def task(label, out_dir, image, arch, override=None):
    return {'label': label, 'out_dir': out_dir, 'image': image, 'arch': arch, 'args': build_args(arch, override)}


def run_tasks(tasks):
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    devices = [f'cuda:{i}' for i in range(n)] or ['cpu']
    pending = [t for t in tasks if not is_done(t['out_dir'], t['arch'])]
    log(f'{len(pending)} of {len(tasks)} runs pending on {devices}')
    lock = threading.Lock()

    def worker(device):
        while True:
            with lock:
                if not pending:
                    return
                t = pending.pop(0)
            os.makedirs(t['out_dir'], exist_ok=True)
            cmd = [sys.executable, '-m', 'method.train', '--image', f'data/kodak/{t["image"]}.png',
                   *t['args'], '--output_dir', t['out_dir'], '--device', device]
            t0 = time.time()
            with open(os.path.join(t['out_dir'], f'{method_name(t["arch"])}_train.log'), 'w') as f:
                rc = subprocess.call(cmd, cwd=WS, stdout=f, stderr=subprocess.STDOUT)
            log(f'{t["label"]}/{t["image"]} on {device}: rc={rc} {time.time() - t0:.0f}s')

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


def phase1_tasks():
    tasks = []
    sweep_imgs = CFG['sweep_images']
    for name, spec in CFG['sweep'].items():
        if spec['arch'] == 'relu_mlp':
            tasks += [task(name, os.path.join(RUNS, f'iter11_{name}', i), i, spec['arch'], spec['override'])
                      for i in sweep_imgs]
    ref_order = sweep_imgs + [i for i in TRAIN_IDS + TEST_IDS if i not in sweep_imgs]
    tasks += [task('ref_ffn', os.path.join(REF_DIR, i), i, 'relu_ffn') for i in ref_order]
    for name, spec in CFG['sweep'].items():
        if spec['arch'] == 'relu_ffn':
            tasks += [task(name, os.path.join(RUNS, f'iter11_{name}', i), i, spec['arch'], spec['override'])
                      for i in sweep_imgs]
    return tasks


def reported(out_dir, arch):
    path = os.path.join(out_dir, f'{method_name(arch)}_record.json')
    if not os.path.exists(path):
        return None
    return json.load(open(path)).get('reported_metrics')


def select():
    """Composite (proxy units): dPSNR/1dB + 0.4 * dSSIM/0.02, mean over sweep images."""
    out = {'rule': 'mean over kodim01/03/05 of (PSNR - PSNR_ref) + 0.4 * (SSIM - SSIM_ref) / 0.02, '
                   'training-time metrics of the selected snapshot', 'relu_mlp': {}, 'relu_ffn': {}}
    for name, spec in CFG['sweep'].items():
        arch = spec['arch']
        vals = []
        for img in CFG['sweep_images']:
            r = reported(os.path.join(RUNS, f'iter11_{name}', img), arch)
            ref = reported(os.path.join(REF_DIR, img), arch)
            if not r or not ref or r.get('psnr') is None or r['psnr'] != r['psnr']:
                vals = None
                break
            vals.append((r['psnr'] - ref['psnr']) + 0.4 * (r['ssim'] - ref['ssim']) / 0.02)
        out[arch][name] = None if vals is None else round(sum(vals) / len(vals), 4)
    for arch, k in (('relu_mlp', 2), ('relu_ffn', 1)):
        ranked = sorted(((v, n) for n, v in out[arch].items() if v is not None), reverse=True)
        out[f'{arch}_selected'] = [n for _, n in ranked[:k]]
    json.dump(out, open(SELECTION, 'w'), indent=2)
    log(f'selection: {json.dumps(out)}')
    return out


def phase2_tasks():
    sel = json.load(open(SELECTION))
    tasks = []
    for name in sel['relu_mlp_selected'] + sel['relu_ffn_selected']:
        spec = CFG['sweep'][name]
        tasks += [task(name, os.path.join(RUNS, f'iter11_{name}', i), i, spec['arch'], spec['override'])
                  for i in TEST_IDS]
    for name, spec in CFG['extra_test_runs'].items():
        tasks += [task(name, os.path.join(RUNS, f'iter11_{name}', i), i, spec['arch'], spec['override'])
                  for i in TEST_IDS]
    # long MLP runs first for load balance
    tasks.sort(key=lambda t: t['arch'] != 'relu_mlp')
    return tasks


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('phase1', 'all'):
        run_tasks(phase1_tasks())
    if what in ('select', 'all'):
        if os.path.exists(SELECTION) and what == 'all':
            log('selection.json exists; keeping it')
        else:
            select()
    if what in ('phase2', 'all'):
        run_tasks(phase2_tasks())


if __name__ == '__main__':
    main()
