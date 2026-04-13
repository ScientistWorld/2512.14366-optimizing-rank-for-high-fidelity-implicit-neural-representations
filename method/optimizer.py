"""
Muon optimizer: Orthogonalizing optimizer for INR training.
Based on: https://kellerjordan.github.io/posts/muon/
Implements the correct Muon algorithm from the reference implementation.
"""
import torch
import torch.nn as nn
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


def muon_update(grad, momentum, lr=0.1, beta=0.95, ns_steps=5, nesterov=True):
    """
    Muon update for a single 2D parameter matrix.
    1. Update momentum: m = lerp(grad, m, beta)
    2. Nesterov direction: update = lerp(grad, m, beta) if nesterov else m
    3. Orthogonalize via Newton-Schulz
    4. Scale by aspect ratio
    5. Apply update: W -= lr * orthogonalized
    """
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    # Scale by aspect ratio: larger dim gets larger norm contribution
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


class Muon(Optimizer):
    """
    Muon optimizer: Combines Nesterov SGD momentum with Newton-Schulz orthogonalization.

    For hidden-layer weight matrices (2D), it applies orthogonalized updates.
    For all other parameters (biases, embeddings, 1D weights), it uses standard Adam.
    """
    def __init__(self, params, lr=1e-3, muon_lr=None, aux_lr=None,
                 beta=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, muon_lr=muon_lr, aux_lr=aux_lr,
                        beta=beta, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            muon_lr = group.get('muon_lr', lr)
            aux_lr = group.get('aux_lr', lr)
            beta = group.get('beta', 0.95)
            nesterov = group.get('nesterov', True)
            ns_steps = group.get('ns_steps', 5)
            weight_decay = group.get('weight_decay', 0.0)

            for param in group['params']:
                if param.grad is None:
                    continue

                grad = param.grad
                is_2d = grad.dim() == 2 and param.shape[0] > 1 and param.shape[1] > 1

                state = self.state[param]
                if len(state) == 0:
                    state['momentum'] = torch.zeros_like(param)

                if is_2d:
                    # Muon: SGD momentum + Newton-Schulz orthogonalization
                    momentum = state['momentum']
                    update = muon_update(
                        grad, momentum, lr=muon_lr, beta=beta,
                        ns_steps=ns_steps, nesterov=nesterov
                    )
                    # Weight decay
                    if weight_decay != 0:
                        param.data.mul_(1 - lr * weight_decay)
                    param.data.add_(update, alpha=-muon_lr)
                else:
                    # Adam for biases, embeddings, etc.
                    if 'exp_avg' not in state:
                        state['exp_avg'] = torch.zeros_like(param)
                        state['exp_avg_sq'] = torch.zeros_like(param)
                    exp_avg = state['exp_avg']
                    exp_avg_sq = state['exp_avg_sq']

                    # Adam bias correction
                    exp_avg.mul_(beta).add_(grad, alpha=1 - beta)
                    exp_avg_sq.mul_(0.999).addcmul_(grad, grad, value=0.001)
                    bias_correct1 = 1 - beta
                    bias_correct2 = 1 - 0.001
                    denom = (exp_avg_sq / bias_correct2).sqrt().add_(1e-8)
                    step = (exp_avg / bias_correct1) / denom
                    if weight_decay != 0:
                        param.data.mul_(1 - aux_lr * weight_decay)
                    param.data.add_(step, alpha=-aux_lr)

        return loss
