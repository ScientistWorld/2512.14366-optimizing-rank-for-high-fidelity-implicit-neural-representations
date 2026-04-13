"""
Muon optimizer: Orthogonalizing optimizer for INR training.
Based on: https://kellerjordan.github.io/posts/muon/
"""
import torch
import torch.nn as nn
from torch.optim.optimizer import Optimizer
from typing import Iterator


def newton_schulz_iteration(G, num_steps=5):
    """
    Newton-Schulz iteration to find the orthogonal matrix closest to G.
    Iteratively applies: Y_{k+1} = (3/2) Y_k - (1/2) Y_k @ (Y_k^T @ Y_k)
    Starting from Y_0 = G / ||G||_F, this converges to Q where Q ≈ G/||G||_2.

    Args:
        G: Gradient matrix
        num_steps: Number of Newton-Schulz iterations

    Returns:
        Q: Orthogonal matrix P @ Q^T closest to G (via Frobenius norm)
    """
    a = G / (G.norm() + 1e-8)

    for _ in range(num_steps):
        a = 1.5 * a - 0.5 * a @ (a.T @ a)

    return a


class Muon(Optimizer):
    """
    Muon optimizer: Combines Newton-Schulz orthogonalization with Adam for INR training.

    For hidden-layer weight matrices (2D), it applies orthogonalized updates.
    For all other parameters (biases, embeddings, 1D weights), it uses standard Adam.
    """
    def __init__(self, params, lr=1e-3, muon_lr=None, aux_lr=None,
                 beta=(0.9, 0.999), weight_decay=0.0, num_steps=5):
        defaults = dict(lr=lr, muon_lr=muon_lr, aux_lr=aux_lr,
                        beta=beta, weight_decay=weight_decay, num_steps=num_steps)
        super().__init__(params, defaults)

    def _init_group(self, group, param, is_2d):
        """Initialize state for a parameter group."""
        state = self.state[param]
        if len(state) == 0:
            state['exp_avg'] = torch.zeros_like(param)
            state['exp_avg_sq'] = torch.zeros_like(param)
            if is_2d:
                # For 2D weights, we'll store the momentum-normalized gradient
                state['muon_m'] = torch.zeros_like(param)
                state['muon_m_sq'] = torch.zeros_like(param)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['beta']
            lr = group.get('lr', group.get('aux_lr', 1e-3))
            muon_lr = group.get('muon_lr', lr)
            aux_lr = group.get('aux_lr', lr)
            num_steps = group.get('num_steps', 5)
            weight_decay = group.get('weight_decay', 0.0)

            for param in group['params']:
                if param.grad is None:
                    continue

                grad = param.grad
                is_2d = grad.dim() == 2 and param.shape[0] > 1 and param.shape[1] > 1

                self._init_group(group, param, is_2d)
                state = self.state[param]

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']

                # Apply weight decay (if any)
                if weight_decay != 0:
                    grad = grad + weight_decay * param

                # Update biased first moment estimate
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Update biased second raw moment estimate
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias-corrected estimates
                bias_correct1 = 1 - beta1
                bias_correct2 = 1 - beta2

                if is_2d:
                    # Muon: Orthogonalize the Adam-normalized gradient
                    # Get the gradient direction: exp_avg / sqrt(exp_avg_sq + eps)
                    # But Muon uses: normalized_grad = exp_avg / (exp_avg_sq.pow(0.5) + eps)
                    denom = exp_avg_sq.sqrt().add_(1e-8)
                    grad_normalized = exp_avg / denom

                    # Apply Newton-Schulz to get orthogonalized update
                    orthogonalized = newton_schulz_iteration(grad_normalized, num_steps=num_steps)

                    # The Muon update: W -= muon_lr * orthogonalized
                    # (no bias correction since we're using the orthogonalized direction)
                    param.data.add_(orthogonalized, alpha=-muon_lr)
                else:
                    # Adam for biases, embeddings, etc.
                    bias_corrected_exp_avg = exp_avg / bias_correct1
                    bias_corrected_exp_avg_sq = exp_avg_sq / bias_correct2
                    denom = bias_corrected_exp_avg_sq.sqrt().add_(1e-8)
                    step = bias_corrected_exp_avg / denom
                    param.data.add_(step, alpha=-aux_lr)

        return loss
