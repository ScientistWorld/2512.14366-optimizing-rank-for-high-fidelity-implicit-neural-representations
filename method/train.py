"""
Training script for INR image overfitting with Muon and Adam optimizers.
"""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import argparse
import json
import os
import sys
import time
from tqdm import tqdm

# Add method/ to path so bare imports work when running as `python3 -m method.train`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimizer import Muon
from inr import create_model
from metrics import LPIPSMetric, evaluate_image


def parse_args():
    parser = argparse.ArgumentParser(description='Train INR on image')
    parser.add_argument('--image', type=str, default='data/kodak/kodim01.png',
                        help='Path to image')
    parser.add_argument('--arch', type=str, default='relu_mlp',
                        choices=['relu_mlp', 'relu_ffn', 'gaussian_mlp', 'gaussian_ffn', 'siren', 'wire', 'finer'],
                        help='INR architecture')
    parser.add_argument('--optimizer', type=str, default='muon', choices=['muon', 'adam'],
                        help='Optimizer: muon or adam')
    parser.add_argument('--epochs', type=int, default=5000,
                        help='Number of training epochs')
    parser.add_argument('--hidden_dim', type=int, default=300,
                        help='Hidden dimension for MLP')
    parser.add_argument('--num_layers', type=int, default=5,
                        help='Number of layers')
    parser.add_argument('--num_frequencies', type=int, default=256,
                        help='Number of Fourier frequencies for FFN')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--muon_lr', type=float, default=0.1,
                        help='Muon learning rate (for hidden layers)')
    parser.add_argument('--aux_lr', type=float, default=0.001,
                        help='Auxiliary Adam LR for non-hidden params')
    parser.add_argument('--batch_size', type=int, default=0,
                        help='Batch size for training (0 = full batch)')
    parser.add_argument('--sigma', type=float, default=10.0,
                        help='Fourier Feature sigma')
    parser.add_argument('--omega0', type=float, default=40.0,
                        help='SIREN/FINER omega0')
    parser.add_argument('--omega_hidden', type=float, default=40.0,
                        help='SIREN/FINER hidden omega')
    parser.add_argument('--gauss_a', type=float, default=0.0236,
                        help='Gaussian activation a parameter (default: sqrt(0.5)/30 ≈ 0.0236)')
    parser.add_argument('--omega_wire', type=float, default=20.0,
                        help='WIRE omega')
    parser.add_argument('--sigma_wire', type=float, default=10.0,
                        help='WIRE sigma')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device')
    parser.add_argument('--eval_every', type=int, default=500,
                        help='Evaluate every N epochs')
    parser.add_argument('--no_lpips', action='store_true',
                        help='Skip LPIPS metric during training (faster)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--muon_beta', type=float, default=0.9,
                        help='Muon momentum (Nesterov)')
    parser.add_argument('--ortho', type=str, default='ns', choices=['ns', 'svd'],
                        help='Orthogonalization: 5-step Newton-Schulz (ns) or exact polar factor via SVD (svd)')
    parser.add_argument('--schedule', type=str, default='cosine', choices=['cosine', 'linear'],
                        help='Learning-rate schedule over the full run (both end near 1e-6)')
    parser.add_argument('--method_name', type=str, default=None,
                        help='Row name written to the record (default: <arch>_<optimizer>)')
    parser.add_argument('--fourier_B', type=str, default='data/ffn_fourier_B.json',
                        help='Fixed Fourier matrix of the relu_ffn architecture')
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_model_config(args):
    """Return model-specific kwargs based on architecture."""
    config = {
        'relu_mlp': {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers},
        'relu_ffn': {'num_frequencies': args.num_frequencies, 'hidden_dim': args.hidden_dim, 'sigma': args.sigma},
        'gaussian_mlp': {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers, 'a': args.gauss_a},
        'gaussian_ffn': {'num_frequencies': args.num_frequencies, 'hidden_dim': args.hidden_dim, 'sigma_enc': args.sigma, 'a': args.gauss_a},
        'siren': {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers, 'omega0': args.omega0, 'omega_hidden': args.omega_hidden},
        'wire': {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers, 'sigma': args.sigma_wire, 'omega': args.omega_wire},
        'finer': {'hidden_dim': args.hidden_dim, 'num_layers': args.num_layers, 'omega0': args.omega0, 'omega_hidden': args.omega_hidden},
    }
    return config.get(args.arch, {})


def get_optimizer(model, args):
    """Create optimizer for the model."""
    hidden_weight_ids = set()
    linear_weights = [
        module.weight
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    for weight in linear_weights[1:-1]:
        hidden_weight_ids.add(id(weight))

    muon_params = []
    aux_params = []

    for name, param in model.named_parameters():
        if id(param) in hidden_weight_ids:
            muon_params.append(param)
        else:
            aux_params.append(param)

    if args.optimizer == 'muon':
        param_groups = [
            dict(params=muon_params, use_muon=True, lr=args.muon_lr),
            dict(params=aux_params, use_muon=False, lr=args.aux_lr),
        ]
        return Muon(
            param_groups,
            weight_decay=getattr(args, 'weight_decay', 0.0),
            beta=args.muon_beta,
            nesterov=True,
            ns_steps=5,
            ortho=args.ortho,
            adam_betas=(0.9, 0.999),
            adam_eps=1e-10,
        )
    else:
        # Standard Adam
        return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))


def get_scheduler(optimizer, args, steps_per_epoch):
    """Create learning rate scheduler (cosine annealing to 1e-6, as in the paper)."""
    total_steps = args.epochs * steps_per_epoch
    if args.schedule == 'linear':
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: max(1.0 - step / total_steps, 1e-5))
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )


def train_epoch(model, coords, pixels, optimizer, scheduler, batch_size, device):
    """Train for one epoch.
    batch_size=0 means full-batch (all pixels in one forward pass)."""
    model.train()

    if batch_size == 0 or batch_size >= coords.shape[0]:
        # Full-batch: single forward/backward pass
        optimizer.zero_grad()
        pred = model(coords)
        loss = F.mse_loss(pred, pixels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        return loss.item()
    else:
        # Mini-batch training
        total_loss = 0
        num_batches = 0
        perm = torch.randperm(coords.shape[0], device=device)
        coords_shuffled = coords[perm]
        pixels_shuffled = pixels[perm]

        for i in range(0, coords.shape[0], batch_size):
            batch_coords = coords_shuffled[i:i+batch_size]
            batch_pixels = pixels_shuffled[i:i+batch_size]

            optimizer.zero_grad()
            pred = model(batch_coords)
            loss = F.mse_loss(pred, batch_pixels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches


def workspace_relative(path):
    """Store portable paths in result records when files are under /home/user."""
    path = os.path.abspath(path)
    try:
        return os.path.relpath(path, '/home/user')
    except ValueError:
        return path


def render_prediction(model, img_tensor, coords, device):
    """Render the INR over the full coordinate grid as a CHW tensor in [0, 1]."""
    model.eval()
    with torch.no_grad():
        pred = model(coords.to(device))
        pred = pred.reshape(img_tensor.shape[1], img_tensor.shape[2], img_tensor.shape[0])
        pred = pred.permute(2, 0, 1)
        return torch.clamp(pred, 0, 1).cpu()


def save_prediction_png(pred_tensor, path):
    """Save a CHW float tensor in [0, 1] as an RGB PNG."""
    pred_np = pred_tensor.permute(1, 2, 0).numpy()
    pred_np = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(pred_np).save(path)


def write_record(path, args, method_name, image_path, weights_path, preview_path,
                 num_params, metrics, best_epoch, elapsed_sec):
    """Write the method-agnostic artifact consumed by eval/ (written once, at the end).

    The evaluator reads only method_name, image_id, architecture and weights;
    it rebuilds the architecture, renders the image itself and recomputes every
    metric. The other fields are informational.
    """
    record = {
        'format_version': 2,
        'method_name': method_name,
        'image_id': os.path.splitext(os.path.basename(image_path))[0],
        'architecture': args.arch,
        'weights': workspace_relative(weights_path),
        'optimizer': args.optimizer,
        'num_params': int(num_params),
        'best_epoch': int(best_epoch),
        'completed_epochs': int(args.epochs),
        'elapsed_sec': float(elapsed_sec),
        'preview_png': workspace_relative(preview_path),
        'reported_metrics': {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in metrics.items()
        },
        'training_args': vars(args),
    }
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)


def load_fixed_fourier_matrix(path):
    with open(path) as f:
        return torch.tensor(json.load(f)['values'], dtype=torch.float32)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"=== INR Training ===")
    print(f"Image: {args.image}")
    print(f"Architecture: {args.arch}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Device: {device}")

    # Load image
    img = Image.open(args.image).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    C, H, W = img_np.shape[2], img_np.shape[0], img_np.shape[1]
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (C, H, W)
    pixels_full = img_tensor.reshape(C, -1).permute(1, 0)  # (N, C)

    # Generate normalized coordinates [-1, 1]
    x = torch.linspace(-1, 1, W)
    y = torch.linspace(-1, 1, H)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)  # (N, 2)
    coords = coords.to(device)
    pixels_full = pixels_full.to(device)

    print(f"Image shape: {C}x{H}x{W}, N={coords.shape[0]} points")

    # Create model
    model_config = get_model_config(args)
    out_dim = C if C > 1 else 1
    model = create_model(args.arch, out_dim=out_dim, **model_config)
    if args.arch == 'relu_ffn':
        # The encoded architecture uses one fixed Fourier matrix (sigma = 10,
        # drawn once with seed 42); every fit must use exactly this matrix.
        fixed_B = load_fixed_fourier_matrix(args.fourier_B)
        if tuple(fixed_B.shape) != tuple(model.encoding.B.shape):
            raise ValueError('fixed Fourier matrix shape does not match --num_frequencies')
        with torch.no_grad():
            model.encoding.B.copy_(fixed_B)
    model = model.to(device)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Create optimizer
    optimizer = get_optimizer(model, args)
    if args.batch_size == 0 or args.batch_size >= coords.shape[0]:
        steps_per_epoch = 1  # Full-batch
    else:
        steps_per_epoch = (coords.shape[0] + args.batch_size - 1) // args.batch_size
    scheduler = get_scheduler(optimizer, args, steps_per_epoch)

    # LPIPS metric (skip if --no_lpips for faster training)
    lpips_metric = None if getattr(args, 'no_lpips', False) else LPIPSMetric(device=device)

    # Training loop
    os.makedirs(args.output_dir, exist_ok=True)

    best_psnr = 0
    best_metrics = None
    best_epoch = 0
    best_state = None
    method_name = args.method_name or f'{args.arch}_{args.optimizer}'
    record_path = os.path.join(args.output_dir, f'{method_name}_record.json')
    if os.path.exists(record_path):
        os.remove(record_path)  # a record only exists for a finished run

    print(f"\nTraining for {args.epochs} epochs...")
    start_time = time.time()

    for epoch in tqdm(range(args.epochs), desc=f"{args.arch}_{args.optimizer}"):
        train_loss = train_epoch(
            model, coords, pixels_full, optimizer, scheduler,
            args.batch_size, device
        )

        # Evaluate
        if (epoch + 1) % args.eval_every == 0 or epoch == 0:
            metrics = evaluate_image(model, img_tensor, coords, device, lpips_metric)
            metrics['loss'] = train_loss

            if metrics['psnr'] > best_psnr:
                best_psnr = metrics['psnr']
                best_metrics = metrics.copy()
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ckpt_path = os.path.join(args.output_dir, f'{method_name}_best.pt')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state': best_state,
                    'metrics': metrics,
                    'args': vars(args),
                }, ckpt_path)

            lpips_str = f"LPIPS={metrics.get('lpips', float('nan')):.4f}" if lpips_metric else "LPIPS=N/A"
            print(f"\nEpoch {epoch+1}: loss={train_loss:.6f}, PSNR={metrics['psnr']:.2f}, "
                  f"SSIM={metrics['ssim']:.4f}, {lpips_str}, "
                  f"best PSNR={best_psnr:.2f}")

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s")
    if best_state is None:  # every check was non-finite: score the last state
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metrics = metrics.copy()
        best_epoch = args.epochs
    lpips_str = f"LPIPS={best_metrics.get('lpips', float('nan')):.4f}" if lpips_metric else "LPIPS=N/A"
    print(f"Best metrics: PSNR={best_metrics['psnr']:.2f}, SSIM={best_metrics['ssim']:.4f}, {lpips_str}")

    # Save final model (last epoch) and the scored weights (best snapshot)
    final_path = os.path.join(args.output_dir, f'{method_name}_final.pt')
    torch.save({
        'epoch': args.epochs,
        'model_state': model.state_dict(),
        'metrics': best_metrics,
        'args': vars(args),
    }, final_path)
    weights_path = os.path.join(args.output_dir, f'{method_name}_weights.pt')
    torch.save(best_state, weights_path)
    model.load_state_dict(best_state)
    preview_path = os.path.join(args.output_dir, f'{method_name}_best.png')
    save_prediction_png(render_prediction(model, img_tensor, coords, device), preview_path)
    write_record(record_path, args, method_name, args.image, weights_path, preview_path,
                 num_params, best_metrics, best_epoch, elapsed)

    print(f"\nResults saved to {args.output_dir}")
    return best_metrics


if __name__ == '__main__':
    main()
