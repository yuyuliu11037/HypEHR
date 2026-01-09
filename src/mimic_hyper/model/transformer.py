from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mimic_hyper.geom import LorentzLayerNorm, LorentzManifold
from .attention import HyperbolicMultiheadAttention


class HyperbolicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        manifold: LorentzManifold,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = HyperbolicMultiheadAttention(dim=dim, num_heads=num_heads, manifold=manifold, dropout=dropout)
        self.norm1 = LorentzLayerNorm(normalized_shape=dim, manifold=manifold)
        self.norm2 = LorentzLayerNorm(normalized_shape=dim, manifold=manifold)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # TODO: implement residuals in Lorentz (via logmap/expmap) appropriately.
        raise NotImplementedError


class HyperbolicTransformerEncoder(nn.Module):
    """Stacked hyperbolic Transformer blocks."""

    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_heads: int,
        manifold: LorentzManifold,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                HyperbolicTransformerBlock(dim=dim, num_heads=num_heads, manifold=manifold, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        return x


