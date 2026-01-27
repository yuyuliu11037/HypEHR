"""
LorentzCLS (vendored from HELM/HyperCore).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from geoopt import ManifoldParameter

from ...manifolds import Lorentz


class LorentzCLS(nn.Module):
    def __init__(self, manifold: Lorentz, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.c = manifold.c
        cls_emb = self.manifold.random_normal(
            (self.out_channels, self.in_channels + 1),
            mean=0,
            std=1.0 / math.sqrt(self.in_channels + 1),
        )
        self.cls = ManifoldParameter(cls_emb, self.manifold, requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(self.out_channels)) if bias else None

    def cinner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x.narrow(-1, 0, 1).mul_(-1)
        return x @ y.transpose(-1, -2)

    def forward(self, x: torch.Tensor, x_manifold: str = "hyp", return_type: str = "neg_dist") -> torch.Tensor:
        if x_manifold != "hyp":
            x = self.manifold.expmap0(torch.cat([torch.zeros_like(x)[..., 0:1], x], dim=-1))
        bias = self.bias if self.bias is not None else 0.0
        dist = -2 * self.c - 2 * self.cinner(x, self.cls) + bias
        dist = dist.clamp(min=0)
        if return_type == "neg_dist":
            return -dist
        if return_type == "prob":
            return 10 / (1.0 + dist)
        if return_type == "neg_log_prob":
            return -10 * torch.log(1.0 + dist)
        raise NotImplementedError

