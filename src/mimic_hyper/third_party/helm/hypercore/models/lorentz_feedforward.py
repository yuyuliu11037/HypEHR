"""
LorentzFeedForward (vendored from HELM/HyperCore).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import nn as hnn
from ..manifolds import Lorentz


class LorentzFeedForward(nn.Module):
    def __init__(self, manifold: Lorentz, dim: int, inter_dim: int):
        super().__init__()
        self.manifold = manifold
        self.c = manifold.c
        self.w1 = hnn.LorentzLinear(self.manifold, dim, inter_dim - 1)
        self.w2 = hnn.LorentzLinear(self.manifold, inter_dim, dim - 1)
        self.w3 = hnn.LorentzLinear(self.manifold, dim, inter_dim - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.silu(self.w1(x, return_space=True))
        x3 = self.w3(x, return_space=True)
        x_space = x1 * x3
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        x = torch.cat([x_time, x_space], dim=-1)
        return self.w2(x)

