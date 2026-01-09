from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .lorentz import LorentzManifold


class LorentzLinear(nn.Module):
    """A geometry-aware linear layer mapping Lorentz points to Lorentz points (skeleton)."""

    def __init__(self, in_features: int, out_features: int, manifold: LorentzManifold) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: implement Lorentz-linear mapping + projection.
        raise NotImplementedError


class LorentzLayerNorm(nn.Module):
    """Placeholder normalization for Lorentz representations (skeleton)."""

    def __init__(self, normalized_shape: int, manifold: LorentzManifold) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.manifold = manifold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: implement appropriate normalization.
        return x


