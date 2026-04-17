"""
Implicit Neural Representation (INR) architectures.
Implements: ReLU MLP, ReLU FFN (Fourier Features), Gaussian MLP, SIREN, WIRE, FINER.
"""
import torch
import torch.nn as nn
import numpy as np
import math


class Sin(nn.Module):
    """Sine activation for SIREN: sin(omega * x)."""
    def __init__(self, omega=1.0):
        super().__init__()
        self.omega = omega

    def forward(self, x):
        return torch.sin(self.omega * x)


class Gaussian(nn.Module):
    """Gaussian activation: exp(-0.5 * x^2 / a^2).
    Paper uses a = sqrt(0.5)/scale where scale=30, giving a ~ 0.0236.
    This matches the WIRE Gaussian exp(-(s0*x)^2) when s0=30."""
    def __init__(self, a=0.0236):
        super().__init__()
        self.a = a

    def forward(self, x):
        return torch.exp(-0.5 * x ** 2 / (self.a ** 2))


class WireActivation(nn.Module):
    """WIRE activation: exp(-(sigma*x)^2) * sin(omega*x).
    Paper uses sigma=10, omega=20."""
    def __init__(self, sigma=10.0, omega=20.0):
        super().__init__()
        self.sigma = sigma
        self.omega = omega

    def forward(self, x):
        return torch.exp(-(x * self.sigma) ** 2) * torch.sin(self.omega * x)


class FinerActivation(nn.Module):
    """FINER activation: sin(omega * (|x|+1) * x) — data-dependent frequency modulation."""
    def __init__(self, omega=40.0):
        super().__init__()
        self.omega = omega

    def forward(self, x):
        scale = torch.abs(x) + 1
        return torch.sin(self.omega * scale * x)


class FourierFeatures(nn.Module):
    """Fourier Feature encoding (Gaussian Fourier Features)."""
    def __init__(self, in_dim=2, num_frequencies=256, sigma=10.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(in_dim, num_frequencies) * sigma,
            requires_grad=False
        )
        self.num_frequencies = num_frequencies

    def forward(self, x):
        # x: (..., in_dim) -> (..., 2 * num_frequencies)
        x_proj = 2 * math.pi * x @ self.B
        return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1)


class INRBase(nn.Module):
    """Base class for INR models with coordinate normalization."""
    def __init__(self, in_dim=2, out_dim=3):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

    def set_image(self, img):
        """Store image dimensions for coordinate mapping."""
        if img.dim() == 3:
            C, H, W = img.shape
        else:
            H, W = img.shape[:2]
            C = img.shape[2] if img.dim() == 3 else 1
        self.img_h = H
        self.img_w = W
        self.out_dim = C

    def coords(self, img_h, img_w, device):
        """Generate normalized coordinates in [-1, 1]."""
        x = torch.linspace(-1, 1, img_w, device=device)
        y = torch.linspace(-1, 1, img_h, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        return coords

    def forward(self, x):
        raise NotImplementedError


class ReLU_MLP(INRBase):
    """Vanilla ReLU MLP for INR representation."""
    def __init__(self, hidden_dim=300, num_layers=5, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        layers = []
        # Input: 2 coords -> hidden_dim
        layers.append(nn.Linear(2, hidden_dim))
        layers.append(nn.ReLU())
        # Paper/official code use a 5-layer MLP with three hidden-to-hidden
        # Linear layers between the input projection and output projection.
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        # Output: hidden_dim -> out_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReLU_FFN(INRBase):
    """ReLU MLP with Fourier Feature encoding. Uses 4-layer MLP per paper."""
    def __init__(self, num_frequencies=256, hidden_dim=256, sigma=10.0, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        self.encoding = FourierFeatures(in_dim=2, num_frequencies=num_frequencies, sigma=sigma)
        encoded_dim = 2 * num_frequencies
        layers = []
        # Input: encoded coords -> hidden_dim
        layers.append(nn.Linear(encoded_dim, hidden_dim))
        layers.append(nn.ReLU())
        # Paper/official code use a 4-layer encoded MLP with two
        # hidden-to-hidden Linear layers after Fourier features.
        for _ in range(2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        # Output: hidden_dim -> out_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x_enc = self.encoding(x)
        return self.net(x_enc)


class Gaussian_MLP(INRBase):
    """MLP with Gaussian activation functions.
    Uses Kaiming initialization. The Gaussian width parameter `a` controls
    the frequency content — smaller a gives higher frequencies but is harder
    to optimize."""
    def __init__(self, hidden_dim=300, num_layers=5, a=0.0236, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        self.a = a
        layers = []
        # Input: 2 coords -> hidden_dim
        layers.append(nn.Linear(2, hidden_dim))
        self._init_layer(layers[-1], fan_in=2)
        layers.append(Gaussian(a=a))
        # Keep the same depth convention as the ReLU MLP.
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            self._init_layer(layers[-1], fan_in=hidden_dim)
            layers.append(Gaussian(a=a))
        # Output: hidden_dim -> out_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _init_layer(self, layer, fan_in):
        """Initialize weights proportional to a to keep pre-activations small."""
        bound = self.a / math.sqrt(fan_in)
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        return self.net(x)


class SIREN(INRBase):
    """Sinusoidal Representation Network."""
    def __init__(self, hidden_dim=300, num_layers=5, omega0=40.0, omega_hidden=40.0, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        layers = []
        # First layer with special initialization (for SIREN)
        layers.append(nn.Linear(2, hidden_dim))
        self._init_first_layer(layers[-1], omega0)
        layers.append(Sin(omega=omega0))
        # Keep the same depth convention as the ReLU MLP.
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            self._init_hidden_layer(layers[-1], omega_hidden)
            layers.append(Sin(omega=omega_hidden))
        # Output: hidden_dim -> out_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _init_first_layer(self, layer, omega0):
        in_features = layer.weight.shape[1]
        bound = 1.0 / in_features
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def _init_hidden_layer(self, layer, omega_hidden):
        fan_in = layer.weight.shape[1]
        bound = math.sqrt(6 / fan_in) / omega_hidden
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        return self.net(x)


class Gaussian_FFN(INRBase):
    """Gaussian MLP with Fourier Feature encoding. Uses 4-layer MLP per paper."""
    def __init__(self, num_frequencies=256, hidden_dim=256, sigma_enc=10.0, a=0.0236, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        self.a = a
        self.encoding = FourierFeatures(in_dim=2, num_frequencies=num_frequencies, sigma=sigma_enc)
        encoded_dim = 2 * num_frequencies
        layers = []
        layers.append(nn.Linear(encoded_dim, hidden_dim))
        self._init_layer(layers[-1], fan_in=encoded_dim)
        layers.append(Gaussian(a=a))
        # Keep the same encoded depth convention as the ReLU FFN.
        for _ in range(2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            self._init_layer(layers[-1], fan_in=hidden_dim)
            layers.append(Gaussian(a=a))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _init_layer(self, layer, fan_in):
        """Initialize weights proportional to a to keep pre-activations small."""
        bound = self.a / math.sqrt(fan_in)
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        x_enc = self.encoding(x)
        return self.net(x_enc)


class WIRE(INRBase):
    """Wavelet Implicit Neural Representation.
    Uses weight initialization scaled by 1/omega to keep pre-activations
    in the active range of the Gabor wavelet activation."""
    def __init__(self, hidden_dim=300, num_layers=5, sigma=10.0, omega=20.0, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        self.sigma = sigma
        self.omega = omega
        layers = []
        layers.append(nn.Linear(2, hidden_dim))
        self._init_first_layer(layers[-1])
        layers.append(WireActivation(sigma=sigma, omega=omega))
        # Keep the same depth convention as the ReLU MLP.
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            self._init_hidden_layer(layers[-1])
            layers.append(WireActivation(sigma=sigma, omega=omega))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _init_first_layer(self, layer):
        """First layer: uniform in [-1/fan_in, 1/fan_in] like SIREN."""
        fan_in = layer.weight.shape[1]
        bound = 1.0 / fan_in
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def _init_hidden_layer(self, layer):
        """Hidden layers: sqrt(6/fan_in)/omega to keep pre-activations small."""
        fan_in = layer.weight.shape[1]
        bound = math.sqrt(6 / fan_in) / self.omega
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def forward(self, x):
        return self.net(x)


class FINER(INRBase):
    """Frequency-Informed Neural Representation."""
    def __init__(self, hidden_dim=300, num_layers=5, omega0=40.0, omega_hidden=40.0, out_dim=3):
        super().__init__(in_dim=2, out_dim=out_dim)
        layers = []
        layers.append(nn.Linear(2, hidden_dim))
        self._init_first_layer(layers[-1], omega0)
        layers.append(FinerActivation(omega=omega0))
        # Keep the same depth convention as the ReLU MLP.
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            self._init_hidden_layer(layers[-1], omega_hidden)
            layers.append(FinerActivation(omega=omega_hidden))
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def _init_first_layer(self, layer, omega0):
        in_features = layer.weight.shape[1]
        bound = 1.0 / in_features
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)

    def _init_hidden_layer(self, layer, omega):
        fan_in = layer.weight.shape[1]
        bound = math.sqrt(6 / fan_in) / omega
        nn.init.uniform_(layer.weight, -bound, bound)
        # Bias init: 1/sqrt(2) following FINER paper (liu2024finer)
        nn.init.uniform_(layer.bias, -1.0 / math.sqrt(2), 1.0 / math.sqrt(2))

    def forward(self, x):
        return self.net(x)


# Registry of available architectures
ARCHITECTURES = {
    'relu_mlp': ReLU_MLP,
    'relu_ffn': ReLU_FFN,
    'gaussian_mlp': Gaussian_MLP,
    'gaussian_ffn': Gaussian_FFN,
    'siren': SIREN,
    'wire': WIRE,
    'finer': FINER,
}


def create_model(name, **kwargs):
    """Factory function to create INR models."""
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}. Available: {list(ARCHITECTURES.keys())}")
    return ARCHITECTURES[name](**kwargs)
