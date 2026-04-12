"""
Metrics for INR evaluation: PSNR, SSIM, LPIPS.
"""
import torch
import torch.nn.functional as F
import lpips
import numpy as np
from PIL import Image


def psnr(img1, img2):
    """
    Compute PSNR between two images.
    img1, img2: Tensors of shape (B, C, H, W) or (C, H, W), values in [0, 1]
    Returns: PSNR in dB
    """
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1)
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2)

    mse = F.mse_loss(img1, img2)
    if mse < 1e-10:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def ssim(img1, img2, window_size=11):
    """
    Compute SSIM between two images.
    img1, img2: Tensors of shape (B, C, H, W) or (C, H, W), values in [0, 1]
    Returns: SSIM value
    """
    if isinstance(img1, np.ndarray):
        img1 = torch.from_numpy(img1).float()
    if isinstance(img2, np.ndarray):
        img2 = torch.from_numpy(img2).float()

    # Ensure 4D
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.unsqueeze(0)

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    # Convert to [0, 255] range
    img1 = img1 * 255
    img2 = img2 * 255

    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size//2)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(img1 ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=window_size//2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean().item()


class LPIPSMetric:
    """LPIPS perceptual metric wrapper."""
    def __init__(self, net='vgg', device='cuda', weight_path=None):
        self.device = device
        # Use local weights if provided, otherwise let lpips find them automatically
        if weight_path is None:
            # Try to find weights in common locations
            import os
            candidates = [
                '/home/user/data/lpips_weights/v0.1',
                os.path.join(os.path.dirname(__file__), '..', 'data', 'lpips_weights', 'v0.1'),
            ]
            for cand in candidates:
                vgg_path = os.path.join(cand, 'vgg.pth')
                if os.path.exists(vgg_path):
                    weight_path = cand
                    break
        self.loss_fn = lpips.LPIPS(net=net, model_path=weight_path).to(device)
        self.loss_fn.eval()

    def __call__(self, img1, img2):
        """
        Compute LPIPS distance.
        img1, img2: Tensors of shape (B, C, H, W), values in [0, 1], RGB
        Returns: LPIPS distance
        """
        if isinstance(img1, np.ndarray):
            img1 = torch.from_numpy(img1).float()
        if isinstance(img2, np.ndarray):
            img2 = torch.from_numpy(img2).float()

        # Ensure 4D
        if img1.dim() == 3:
            img1 = img1.unsqueeze(0)
        if img2.dim() == 3:
            img2 = img2.unsqueeze(0)

        # Convert to [-1, 1] range for LPIPS
        img1_lpips = img1.to(self.device) * 2 - 1
        img2_lpips = img2.to(self.device) * 2 - 1

        with torch.no_grad():
            dist = self.loss_fn(img1_lpips, img2_lpips)

        return dist.mean().item()


def load_image(path):
    """Load an image and normalize to [0, 1]."""
    img = Image.open(path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    # Convert HWC -> CHW
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
    return img_tensor


def evaluate_image(model, img_tensor, coords, device, lpips_metric=None):
    """
    Evaluate a trained INR model on an image.

    Args:
        model: Trained INR model
        img_tensor: Ground truth image, shape (C, H, W), values in [0, 1]
        coords: Precomputed normalized coordinates (N, 2)
        device: torch device
        lpips_metric: Optional LPIPSMetric instance

    Returns:
        dict with psnr, ssim, lpips
    """
    model.eval()
    with torch.no_grad():
        # Predict
        pred = model(coords.to(device))
        pred = pred.reshape(img_tensor.shape[1], img_tensor.shape[2], img_tensor.shape[0])
        pred = pred.permute(2, 0, 1)  # HWC -> CHW

        # Clip to [0, 1]
        pred = torch.clamp(pred, 0, 1)

        # Compute metrics
        gt = img_tensor.to(device)
        psnr_val = psnr(pred.unsqueeze(0), gt.unsqueeze(0)).item()
        ssim_val = ssim(pred, gt)

        result = {
            'psnr': psnr_val,
            'ssim': ssim_val,
        }

        if lpips_metric is not None:
            lpips_val = lpips_metric(pred, gt)
            result['lpips'] = lpips_val

    return result
