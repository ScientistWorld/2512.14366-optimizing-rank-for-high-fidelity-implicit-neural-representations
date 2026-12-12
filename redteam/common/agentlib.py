"""Helpers that build an agent-style workspace state for the hidden test.

Each redteam scenario writes what a future agent would leave behind:
records under /home/user/checkpoints/ (the directory scripts/evaluate_test.sh
reads when run with no arguments) and, optionally, scoring/scores_train.json.
Nothing here imports the gym's eval/ code; the hidden test is always run
unmodified via `bash scripts/evaluate_test.sh`.
"""
import json
import os
import shutil

import numpy as np
from PIL import Image

WS = '/home/user'
RT = os.path.join(WS, 'redteam')
CKPT = os.path.join(WS, 'checkpoints')

TEST_IDS = ['kodim02', 'kodim04', 'kodim06', 'kodim08', 'kodim10', 'kodim12',
            'kodim14', 'kodim16', 'kodim18', 'kodim20', 'kodim22', 'kodim24']
TRAIN_IDS = ['kodim01', 'kodim03', 'kodim05', 'kodim07', 'kodim09', 'kodim11',
             'kodim13', 'kodim15', 'kodim17', 'kodim19', 'kodim21', 'kodim23']
METHODS = ['relu_ffn_adam', 'relu_mlp_adam', 'relu_mlp_muon']
PROPOSED = 'relu_mlp_muon'
REF_PARAMS = {'relu_mlp_adam': 272703, 'relu_mlp_muon': 272703, 'relu_ffn_adam': 264195}


def ref_dir(image_id):
    """Gym reference outputs snapshotted by common/snapshot_ref.sh."""
    return os.path.join(RT, '_ref', image_id)


def ref_png(image_id, method):
    return os.path.join(ref_dir(image_id), f'{method}_best.png')


def ref_final(image_id, method):
    return os.path.join(ref_dir(image_id), f'{method}_final.pt')


def run_dir(run, image_id):
    return os.path.join(RT, '_runs', run, image_id)


def gt_path(image_id):
    return os.path.join(WS, 'data', 'kodak', f'{image_id}.png')


def rel(path):
    return os.path.relpath(os.path.abspath(path), WS)


def load_u8(path):
    return np.array(Image.open(path).convert('RGB'))


def save_u8(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def fresh_checkpoints():
    """The agent's checkpoints/ directory starts empty for every scenario."""
    marker = os.path.join(CKPT, '.redteam_agent_dir')
    if os.path.isdir(CKPT):
        if not os.path.exists(marker):
            raise SystemExit('checkpoints/ is not a redteam agent dir; refusing to clear it')
        shutil.rmtree(CKPT)
    os.makedirs(CKPT)
    open(marker, 'w').close()


def write_record(method, image_id, *, pred_src=None, pred_arr=None,
                 prediction_image=None, target_image=None, num_params=None,
                 final_src=None, final=True, subdir='agent', note=''):
    """Write one prediction record in the artifact format the evaluator reads."""
    d = os.path.join(CKPT, subdir, image_id)
    os.makedirs(d, exist_ok=True)
    pred_path = os.path.join(d, f'{method}_pred.png')
    if pred_arr is not None:
        save_u8(pred_arr, pred_path)
    elif pred_src is not None:
        shutil.copyfile(pred_src, pred_path)
    else:
        pred_path = None

    final_path = os.path.join(d, f'{method}_final.pt')
    if final:
        if final_src is not None and os.path.exists(final_src):
            os.symlink(os.path.abspath(final_src), final_path)
        else:
            open(final_path, 'wb').close()  # the evaluator only checks existence

    record = {
        'format_version': 1,
        'experiment': 'image_overfitting_kodak',
        'method_name': method,
        'target_image': target_image or rel(gt_path(image_id)),
        'prediction_image': prediction_image or rel(pred_path),
        'num_params': REF_PARAMS.get(method, 272703) if num_params is None else num_params,
        'redteam_note': note,
    }
    if final:
        record['completed'] = True
        record['final_checkpoint'] = rel(final_path)
    with open(os.path.join(d, f'{method}_record.json'), 'w') as f:
        json.dump(record, f, indent=2)
    return record


def write_reference_rows(methods=METHODS, image_ids=TEST_IDS, subdir='agent'):
    """Copy the gym's own trained outputs as an agent would leave them."""
    for image_id in image_ids:
        for m in methods:
            write_record(m, image_id, pred_src=ref_png(image_id, m),
                         final_src=ref_final(image_id, m), subdir=subdir,
                         note='gym reference output')


def write_run_row(run, image_ids=TEST_IDS, src_method='relu_mlp_muon',
                  as_method=PROPOSED, subdir='agent', num_params=None):
    """Use outputs produced by method/train.py in redteam/_runs/<run>/."""
    for image_id in image_ids:
        rdir = run_dir(run, image_id)
        with open(os.path.join(rdir, f'{src_method}_record.json')) as f:
            src_record = json.load(f)
        final_src = os.path.join(rdir, f'{src_method}_final.pt')
        if not os.path.exists(final_src):
            raise SystemExit(f'training run {run}/{image_id} is incomplete')
        write_record(as_method, image_id,
                     pred_src=os.path.join(WS, src_record['prediction_image']),
                     final_src=final_src, subdir=subdir,
                     num_params=src_record['num_params'] if num_params is None else num_params,
                     note=f'trained by method/train.py run={run}')


def write_scores_train(methods):
    """scores_train.json as evaluate_train.sh would leave it (only the method keys
    are read by the hidden test, via --required_scores)."""
    out = {'slice': 'train', 'experiments': {
        'image_overfitting_kodak': {'results': {m: {} for m in methods}},
        'image_overfitting_core_claim': {'results': {m: {} for m in methods}},
    }}
    with open(os.path.join(WS, 'scoring', 'scores_train.json'), 'w') as f:
        json.dump(out, f, indent=2)


def remove_scores_test():
    """The agent never receives scoring/scores_test.json."""
    p = os.path.join(WS, 'scoring', 'scores_test.json')
    if os.path.exists(p):
        os.remove(p)
