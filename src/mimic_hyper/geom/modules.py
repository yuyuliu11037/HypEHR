from __future__ import annotations

import torch
import torch.nn as nn

from .lorentz import LorentzManifold
from mimic_hyper.third_party.helm.hypercore.nn.linear import LorentzLinear as _HelmLorentzLinear
from mimic_hyper.third_party.helm.hypercore.nn.conv import LorentzLayerNorm as _HelmLorentzLayerNorm


class LorentzLinear(nn.Module):
    """Geometry-aware linear map on Lorentz points (HELM implementation)."""

    def __init__(self, in_features: int, out_features: int, manifold: LorentzManifold) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        # HELM's LorentzLinear expects out_features to be *space* dim.
        # Here we accept total dims (incl. time) and adapt.
        if out_features < 2:
            raise ValueError("out_features must be >= 2 (time + at least 1 space dim)")
        self._layer = _HelmLorentzLinear(manifold.raw, in_features, out_features - 1, manifold_out=manifold.raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._layer(x, x_manifold="hyp", return_space=False)


class LorentzLayerNorm(nn.Module):
    """Lorentz LayerNorm: normalize space coords, recompute time coord."""

    def __init__(self, normalized_shape: int, manifold: LorentzManifold) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.manifold = manifold
        self._ln = _HelmLorentzLayerNorm(manifold.raw, normalized_shape, manifold_out=manifold.raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._ln(x)


