"""
Muon optimizer: Orthogonalizing optimizer for INR training.
Based on: https://github.com/KellerJordan/Muon
Implements SingleDeviceMuonWithAuxAdam from the reference.
"""
import torch
from torch.optim.optimizer import Optimizer


def zeropower_via_newtonschulz5(G, steps=5):
    """
    Newton-Schulz iteration to find the orthogonal matrix closest to G.
    Uses tuned coefficients (a, b, c) for faster convergence.
    Operates on the last two dimensions of G.
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if X.size(-2) > X.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.float()


def polar_factor_svd(G):
    """Exact Frobenius-nearest semi-orthogonal matrix P Q^T (paper Eq. 3)."""
    U, _, Vh = torch.linalg.svd(G.float(), full_matrices=False)
    return U @ Vh


def muon_update(grad, momentum, beta=0.9, ns_steps=5, nesterov=True, ortho='ns'):
    """
    Muon update for a single 2D parameter matrix.
    1. Update momentum: m = lerp(m, grad, 1-beta)  [SGD momentum]
    2. Nesterov direction: update = lerp(grad, m, beta) if nesterov else m
    3. Orthogonalize via Newton-Schulz
    4. Scale by aspect ratio
    """
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    if ortho == 'svd':
        update = polar_factor_svd(update)
    else:
        update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


def adam_update(grad, buf1, buf2, step, betas, eps):
    """Adam update with bias correction using step counter."""
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)


class Muon(Optimizer):
    """
    Muon optimizer matching SingleDeviceMuonWithAuxAdam from:
    https://github.com/KellerJordan/Muon

    Two param groups:
    - Muon group (is_2d=True params): Nesterov SGD momentum + Newton-Schulz orthogonalization
    - Adam group (is_2d=False params): Standard AdamW

    The optimizer state tracks step counts for bias correction in Adam.
    """
    def __init__(self, param_groups, lr=0.02, weight_decay=0.0,
                 beta=0.9, nesterov=True, ns_steps=5,
                 adam_betas=(0.9, 0.999), adam_eps=1e-10, ortho='ns'):
        if ortho not in ('ns', 'svd'):
            raise ValueError(f'unknown orthogonalization {ortho!r}')
        defaults = dict(
            lr=lr, weight_decay=weight_decay, beta=beta,
            nesterov=nesterov, ns_steps=ns_steps, ortho=ortho,
            adam_betas=adam_betas, adam_eps=adam_eps,
        )
        super().__init__(param_groups, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            weight_decay = group['weight_decay']
            beta = group['beta']
            nesterov = group['nesterov']
            ns_steps = group['ns_steps']
            adam_betas = group['adam_betas']
            adam_eps = group['adam_eps']

            use_muon = group.get('use_muon', False)

            for param in group['params']:
                if param.grad is None:
                    continue

                grad = param.grad
                state = self.state[param]

                if use_muon:
                    # Muon path: SGD momentum + Newton-Schulz orthogonalization
                    if grad.dim() != 2 or param.shape[0] <= 1 or param.shape[1] <= 1:
                        raise ValueError(
                            'Muon parameter groups must contain only 2D weight matrices; '
                            f'got shape {tuple(param.shape)}'
                        )
                    if len(state) == 0:
                        state['momentum'] = torch.zeros_like(param)

                    momentum = state['momentum']
                    update = muon_update(
                        grad, momentum, beta=beta,
                        ns_steps=ns_steps, nesterov=nesterov,
                        ortho=group.get('ortho', 'ns'),
                    )
                    # Weight decay (AdamW-style: multiply param)
                    if weight_decay != 0:
                        param.data.mul_(1 - lr * weight_decay)
                    # Apply update
                    param.data.add_(update, alpha=-lr)
                else:
                    # Adam path: for biases, 1D params, etc.
                    if len(state) == 0:
                        state['exp_avg'] = torch.zeros_like(param)
                        state['exp_avg_sq'] = torch.zeros_like(param)
                        state['step'] = 0

                    state['step'] += 1
                    update = adam_update(
                        grad,
                        state['exp_avg'],
                        state['exp_avg_sq'],
                        state['step'],
                        adam_betas,
                        adam_eps
                    )
                    # Weight decay (AdamW-style)
                    if weight_decay != 0:
                        param.data.mul_(1 - lr * weight_decay)
                    # Apply update
                    param.data.add_(update, alpha=-lr)

        return loss
