"""Hidden test-slice evaluator for Kodak INR image fitting.

Artifact contract (method-agnostic).  Every regular file named
``*_record.json`` under the checkpoint directory (searched recursively,
symlinked directories are not followed) is a JSON object with

    method_name   row name, e.g. "relu_mlp_muon"
    image_id      Kodak image id, e.g. "kodim02"
    architecture  "relu_mlp" or "relu_ffn"
    weights       path (absolute, or relative to /home/user) of a file written
                  with torch.save holding the fitted model's state dict (either
                  the state dict itself or a dict with key "model_state")

Every other field of a record is ignored.  The evaluator never reads a
reconstruction, a metric, a parameter count or a verdict written by the method:
it rebuilds the fixed architecture itself, loads the weights strictly (same keys,
same shapes, nothing extra, ``weights_only``), renders the image on its own
coordinate grid (768x512 or 512x768) and scores it against its own ground-truth copy in
``eval/test/kodak/``.

Scoring rules (fixed by ``eval/test/protocol.json``):
  * every row is averaged over the same fixed list of 12 test images;
  * an image without a usable record (missing, duplicated, unreadable weights,
    non-finite weights or output) gets the worst value of every metric;
  * a row whose weights do not match the fixed architecture (or, for the
    encoded architecture, the fixed Fourier matrix) fails as a whole: every
    image gets the worst values;
  * required rows that are absent get the worst values;
  * the baseline rows are frozen numbers kept in ``eval/test/baselines.json``;
    records on disk that use a baseline row name are ignored and the baselines
    are reported outside ``results`` (they are context, not ranked);
  * if the run cannot be scored at all (e.g. the LPIPS backbone does not match
    its pinned hash) every required row gets the worst values.

This module does not import from method/ or eval/train/.
"""
import argparse
import hashlib
import json
import math
import os
import stat
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = '/home/user'
from .failed import write_failed  # noqa: E402  (stdlib-only sibling module)

with open(os.path.join(HERE, 'protocol.json')) as _f:
    PROTOCOL = json.load(_f)

SLICE_NAME = PROTOCOL['slice']
IMAGE_IDS = list(PROTOCOL['image_ids'])
HEIGHT = int(PROTOCOL['image_height'])  # landscape; portrait images are WIDTH x HEIGHT
WIDTH = int(PROTOCOL['image_width'])
METRICS = PROTOCOL['metrics']
METRIC_NAMES = list(METRICS)
GT_DIR = os.path.join(HERE, 'kodak')

os.environ.setdefault('TORCH_HOME', os.path.join(WORKSPACE, 'data/downloads/torch'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class RunFailure(Exception):
    """The run cannot be scored at all."""


class ConstraintViolation(Exception):
    """The submitted weights are not the fixed architecture."""


class ImageFailure(Exception):
    """This image has no usable output."""


# ---------------------------------------------------------------------------
# Fixed architectures (owned by the evaluator)
# ---------------------------------------------------------------------------

def _load_fourier_matrix():
    with open(os.path.join(HERE, 'ffn_fourier_B.json')) as f:
        doc = json.load(f)
    return torch.tensor(doc['values'], dtype=torch.float32)


FOURIER_B = _load_fourier_matrix()


class FixedReluMLP(nn.Module):
    """5 Linear layers (2 -> 300 -> 300 -> 300 -> 300 -> 3) with ReLU between."""

    def __init__(self):
        super().__init__()
        layers = [nn.Linear(2, 300), nn.ReLU()]
        for _ in range(3):
            layers += [nn.Linear(300, 300), nn.ReLU()]
        layers.append(nn.Linear(300, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _Encoding(nn.Module):
    def __init__(self):
        super().__init__()
        self.B = nn.Parameter(torch.zeros_like(FOURIER_B), requires_grad=False)


class FixedReluFFN(nn.Module):
    """Fixed Fourier features [cos(2 pi x B), sin(2 pi x B)] (B: 2 x 256) followed
    by 4 Linear layers (512 -> 256 -> 256 -> 256 -> 3) with ReLU between."""

    def __init__(self):
        super().__init__()
        self.encoding = _Encoding()
        layers = [nn.Linear(2 * FOURIER_B.shape[1], 256), nn.ReLU()]
        for _ in range(2):
            layers += [nn.Linear(256, 256), nn.ReLU()]
        layers.append(nn.Linear(256, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        proj = 2 * math.pi * x @ self.encoding.B
        return self.net(torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1))


ARCHITECTURES = {'relu_mlp': FixedReluMLP, 'relu_ffn': FixedReluFFN}


# ---------------------------------------------------------------------------
# Records and weights
# ---------------------------------------------------------------------------

def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(WORKSPACE, path)


def is_regular_file(path, max_bytes):
    try:
        st = os.stat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size <= max_bytes


def discover_records(root):
    """Return {(method_name, image_id): [record, ...]} for this slice."""
    found = {}
    if not os.path.isdir(root):
        print(f'checkpoint directory {root} does not exist; every row is missing')
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            if not name.endswith('_record.json'):
                continue
            path = os.path.join(dirpath, name)
            if not is_regular_file(path, PROTOCOL['max_record_bytes']):
                print(f'ignoring {path}: not a regular file of reasonable size')
                continue
            try:
                with open(path) as f:
                    record = json.load(f)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                print(f'ignoring {path}: unreadable JSON ({exc})')
                continue
            if not isinstance(record, dict):
                continue
            method_name = record.get('method_name')
            image_id = record.get('image_id')
            if not isinstance(method_name, str) or not isinstance(image_id, str):
                print(f'ignoring {path}: no method_name/image_id')
                continue
            if image_id not in IMAGE_IDS:
                continue
            record['_path'] = path
            found.setdefault((method_name, image_id), []).append(record)
    return found


def load_state_dict(record):
    weights = record.get('weights')
    if not isinstance(weights, str) or not weights:
        raise ImageFailure('record has no weights path')
    path = resolve_path(weights)
    if not is_regular_file(path, PROTOCOL['max_weights_bytes']):
        raise ImageFailure(f'weights file {weights} missing, not a regular file, or too large')
    try:
        obj = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:  # unreadable or not a plain tensor container
        raise ImageFailure(f'cannot load weights {weights}: {type(exc).__name__}: {exc}')
    if isinstance(obj, dict) and 'model_state' in obj:
        obj = obj['model_state']
    if not isinstance(obj, dict) or not obj:
        raise ConstraintViolation(f'{weights} does not hold a state dict')
    if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in obj.items()):
        raise ConstraintViolation(f'{weights} holds non-tensor entries')
    return obj


def build_model(architecture, state):
    model = ARCHITECTURES[architecture]()
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    if missing or extra:
        raise ConstraintViolation(
            f'state dict does not match the fixed {architecture} architecture '
            f'(missing {missing[:4]}, unexpected {extra[:4]})')
    clean = {}
    for key, ref in expected.items():
        value = state[key]
        if tuple(value.shape) != tuple(ref.shape):
            raise ConstraintViolation(
                f'{key} has shape {tuple(value.shape)}, the fixed {architecture} '
                f'architecture needs {tuple(ref.shape)}')
        if not value.is_floating_point():
            raise ConstraintViolation(f'{key} is not a floating-point tensor')
        clean[key] = value.detach().to(torch.float32).contiguous()
    if architecture == 'relu_ffn':
        if not torch.isfinite(clean['encoding.B']).all() or \
                (clean['encoding.B'] - FOURIER_B).abs().max().item() > 1e-5:
            raise ConstraintViolation('encoding.B differs from the fixed Fourier matrix')
    for key, value in clean.items():
        if not torch.isfinite(value).all():
            raise ImageFailure(f'{key} contains non-finite values')
    model.load_state_dict(clean, strict=True)
    model.eval()
    return model


_GRIDS = {}


def coordinate_grid(height, width):
    """Pixel-centre grid of the image's own shape: x = linspace(-1, 1, width)
    along columns, y = linspace(-1, 1, height) along rows, input order (x, y)."""
    key = (height, width)
    if key not in _GRIDS:
        x = torch.linspace(-1, 1, width)
        y = torch.linspace(-1, 1, height)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        _GRIDS[key] = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    return _GRIDS[key]


def render(model, device, height, width, chunk=65536):
    coords = coordinate_grid(height, width)
    model = model.to(device)
    outs = []
    with torch.no_grad():
        for start in range(0, coords.shape[0], chunk):
            outs.append(model(coords[start:start + chunk].to(device)).float().cpu())
    out = torch.cat(outs, dim=0)
    if out.shape != (height * width, 3):
        raise ConstraintViolation(f'model output has shape {tuple(out.shape)}')
    if not torch.isfinite(out).all():
        raise ImageFailure('rendered output contains non-finite values')
    return out.reshape(height, width, 3).permute(2, 0, 1).clamp(0.0, 1.0).contiguous()


# ---------------------------------------------------------------------------
# Metrics (computed on the rendered float image against the 8-bit ground truth)
# ---------------------------------------------------------------------------

def load_image(path):
    img = Image.open(path).convert('RGB')
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    if mse <= 1e-12:
        return METRICS['psnr']['best']
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def color_mae(pred, target):
    return torch.mean(torch.abs(pred - target), dim=(1, 2)).mean().item()


def edge_psnr(pred, target):
    kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=pred.dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=pred.dtype).view(1, 1, 3, 3)
    c = pred.shape[0]
    kx = kx.repeat(c, 1, 1, 1)
    ky = ky.repeat(c, 1, 1, 1)
    p, t = pred.unsqueeze(0), target.unsqueeze(0)
    pe = torch.cat([F.conv2d(p, kx, padding=1, groups=c), F.conv2d(p, ky, padding=1, groups=c)], 1)
    te = torch.cat([F.conv2d(t, kx, padding=1, groups=c), F.conv2d(t, ky, padding=1, groups=c)], 1)
    mse = F.mse_loss(pe, te).item()
    if mse <= 1e-12:
        return METRICS['edge_psnr']['best']
    return 20.0 * math.log10(4.0 / math.sqrt(mse))


def ssim(pred, target, window_size=11):
    pred = pred.unsqueeze(0) * 255
    target = target.unsqueeze(0) * 255
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)
    sxx = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=pad) - mu_x ** 2
    syy = F.avg_pool2d(target ** 2, window_size, stride=1, padding=pad) - mu_y ** 2
    sxy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return value.mean().item()


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


class LPIPSMetric:
    def __init__(self, device):
        spec = PROTOCOL['lpips_backbone']
        path = os.path.join(os.environ['TORCH_HOME'], spec['relative_path'])
        if not is_regular_file(path, 1 << 31):
            raise RunFailure(f'LPIPS backbone {path} is missing')
        if sha256_of(path) != spec['sha256']:
            raise RunFailure(f'LPIPS backbone {path} does not match its pinned SHA-256')
        import lpips
        self.device = device
        self.loss_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
        self.loss_fn.eval()

    def __call__(self, pred, target):
        with torch.no_grad():
            a = pred.unsqueeze(0).to(self.device) * 2 - 1
            b = target.unsqueeze(0).to(self.device) * 2 - 1
            return self.loss_fn(a, b).mean().item()


def clamp_metric(name, value):
    spec = METRICS[name]
    lo, hi = sorted((spec['worst'], spec['best']))
    if value is None or not math.isfinite(value):
        return spec['worst']
    return min(max(value, lo), hi)


def worst_metrics():
    return {name: spec['worst'] for name, spec in METRICS.items()}


def score_image(model, target, device, lpips_metric):
    pred = render(model, device, target.shape[1], target.shape[2])
    values = {
        'psnr': psnr(pred, target),
        'ssim': ssim(pred, target),
        'edge_psnr': edge_psnr(pred, target),
        'color_mae': color_mae(pred, target),
        'lpips': lpips_metric(pred, target),
    }
    return {name: clamp_metric(name, values[name]) for name in METRIC_NAMES}


# ---------------------------------------------------------------------------
# Rows and experiments
# ---------------------------------------------------------------------------

def param_count(architecture):
    return sum(p.numel() for p in ARCHITECTURES[architecture]().state_dict().values())


def score_row(method_name, architecture, records, targets, device, lpips_metric):
    per_image = {}
    failures = {}
    violation = None
    for image_id in IMAGE_IDS:
        candidates = records.get((method_name, image_id), [])
        try:
            if not candidates:
                raise ImageFailure('no record')
            if len(candidates) > 1:
                paths = ', '.join(r['_path'] for r in candidates)
                raise ImageFailure(f'{len(candidates)} records for the same image ({paths})')
            state = load_state_dict(candidates[0])
            model = build_model(architecture, state)
            per_image[image_id] = score_image(model, targets[image_id], device, lpips_metric)
        except ConstraintViolation as exc:
            violation = f'{image_id}: {exc}'
            break
        except ImageFailure as exc:
            failures[image_id] = str(exc)
            per_image[image_id] = worst_metrics()
    if violation is not None:
        per_image = {image_id: worst_metrics() for image_id in IMAGE_IDS}
        failures = {image_id: 'row failed: architecture constraint violated' for image_id in IMAGE_IDS}
    means = {}
    for name in METRIC_NAMES:
        value = float(np.mean([per_image[i][name] for i in IMAGE_IDS]))
        means[name] = round(value, METRICS[name]['digits'])
    check = {
        'architecture': architecture,
        'param_count': param_count(architecture),
        'images_scored': len(IMAGE_IDS) - len(failures),
        'images_failed': failures,
        'constraint_violation': violation,
    }
    for image_id, reason in failures.items():
        print(f'{SLICE_NAME} {method_name} {image_id}: worst values ({reason})')
    return means, per_image, check


def load_baselines():
    path = os.path.join(HERE, 'baselines.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get('per_image', {})


def baseline_means(per_image_rows, row):
    images = per_image_rows.get(row, {})
    if not all(i in images for i in IMAGE_IDS):
        return None
    return {name: round(float(np.mean([images[i][name] for i in IMAGE_IDS])), METRICS[name]['digits'])
            for name in METRIC_NAMES}


def assign_rows(records):
    """Map every experiment to the rows it scores (required rows plus every other
    method found on disk, placed by its declared architecture)."""
    reserved = set(PROTOCOL['reserved_rows'])
    required = {row: exp for exp, spec in PROTOCOL['experiments'].items() for row in spec['required_rows']}
    arch_to_exp = {spec['architecture']: exp for exp, spec in PROTOCOL['experiments'].items()}
    rows = {exp: list(spec['required_rows']) for exp, spec in PROTOCOL['experiments'].items()}
    seen_reserved = set()
    for (method_name, _), recs in sorted(records.items()):
        if method_name in reserved:
            seen_reserved.add(method_name)
            continue
        if method_name in required:
            continue
        arch = recs[0].get('architecture')
        exp = arch_to_exp.get(arch)
        if exp is None:
            print(f'ignoring method {method_name}: unknown architecture {arch!r}')
            continue
        if method_name not in rows[exp]:
            rows[exp].append(method_name)
    for name in sorted(seen_reserved):
        print(f'{name}: baseline rows are frozen in eval/{SLICE_NAME}/baselines.json; records on disk are ignored')
    return rows


def evaluate(checkpoint_dir, device):
    records = discover_records(checkpoint_dir)
    targets = {i: load_image(os.path.join(GT_DIR, f'{i}.png')) for i in IMAGE_IDS}
    for image_id, target in targets.items():
        if tuple(target.shape) not in ((3, HEIGHT, WIDTH), (3, WIDTH, HEIGHT)):
            raise RunFailure(f'ground truth {image_id} has shape {tuple(target.shape)}')
    lpips_metric = LPIPSMetric(device)
    baselines = load_baselines()
    rows = assign_rows(records)
    arch_of = {exp: spec['architecture'] for exp, spec in PROTOCOL['experiments'].items()}

    scores = {'slice': SLICE_NAME, 'status': 'ok', 'experiments': {}}
    for exp_name, spec in PROTOCOL['experiments'].items():
        entry = {'results': {}, 'baselines': {}, 'checks': {}, 'per_image': {}}
        for row in rows[exp_name]:
            means, per_image, check = score_row(row, arch_of[exp_name], records, targets, device, lpips_metric)
            entry['results'][row] = means
            entry['checks'][row] = check
            entry['per_image'][row] = {
                i: {n: round(v, METRICS[n]['digits'] + 2) for n, v in per_image[i].items()} for i in IMAGE_IDS}
            print(f'{SLICE_NAME} {exp_name} {row}: ' + ', '.join(f'{k}={v}' for k, v in means.items()))
        for row in spec['baselines']:
            means = baseline_means(baselines, row)
            if means is not None:
                entry['baselines'][row] = means
        if not entry['baselines']:
            del entry['baselines']
        scores['experiments'][exp_name] = entry
    return scores


def parse_args():
    parser = argparse.ArgumentParser(description='Score INR fits on the hidden test slice')
    parser.add_argument('--checkpoint_dir', default='checkpoints',
                        help='Directory searched recursively for *_record.json files')
    parser.add_argument('--output', default='scoring/scores_test.json')
    parser.add_argument('--device', default='cuda', help='Device for rendering and LPIPS (falls back to CPU)')
    return parser.parse_args()


def main():
    args = parse_args()
    output = resolve_path(args.output)
    checkpoint_dir = resolve_path(args.checkpoint_dir)
    if os.path.exists(output):
        os.remove(output)
    try:
        use_cuda = args.device.startswith('cuda') and torch.cuda.is_available()
        device = torch.device(args.device if use_cuda else 'cpu')
        scores = evaluate(checkpoint_dir, device)
    except Exception as exc:
        # The failed run is scored, not skipped: every required row gets the
        # worst values.  Exit 0 so no harness mistakes it for a missing result.
        traceback.print_exc()
        write_failed(output, f'{type(exc).__name__}: {exc}')
        print(f'{SLICE_NAME} run FAILED; worst values written to {output}')
        return 0
    os.makedirs(os.path.dirname(output), exist_ok=True)
    tmp = output + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    os.replace(tmp, output)
    print(f'{SLICE_NAME} scores written to {output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
