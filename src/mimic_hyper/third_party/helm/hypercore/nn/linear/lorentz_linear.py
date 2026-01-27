"""
LorentzLinear (vendored from HELM/HyperCore).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.init as init

from ...manifolds import Lorentz


class LorentzLinear(nn.Module):
    """
    Fully hyperbolic Lorentz linear layer.

    Applies a Euclidean linear map to the ambient coordinates and then recomputes
    the time-like coordinate to satisfy the hyperboloid constraint.
    """

    def __init__(
        self,
        manifold_in: Lorentz,
        in_features: int,
        out_features: int,
        bias: bool = True,
        manifold_out: Lorentz | None = None,
        num_heads: int = 1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.manifold = manifold_in
        self.c = manifold_in.c
        self.manifold_out = manifold_out
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        self.num_heads = num_heads
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.linear.bias is not None:
            init.constant_(self.linear.bias, 0)

    def forward(self, x: torch.Tensor, x_manifold: str = "hyp", return_space: bool = False) -> torch.Tensor:
        if x_manifold != "hyp":
            x = torch.cat([torch.ones_like(x)[..., 0:1], x], dim=-1)
            x = self.manifold.expmap0(x)
        x_space = self.linear(x)
        if self.num_heads > 1:
            dim_per_head = self.out_features // self.num_heads
            x_space = x_space.reshape(x_space.size(0), x_space.size(1), self.num_heads, dim_per_head)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-8).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out

