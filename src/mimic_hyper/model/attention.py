from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mimic_hyper.geom import LorentzManifold


class HyperbolicMultiheadAttention(nn.Module):
    """Hyperbolic multi-head self-attention on Lorentz manifold (skeleton)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        manifold: LorentzManifold,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.manifold = manifold
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: (B, L, D+1) Lorentz points; mask: (B, L) or (B, 1, 1, L)."""
        # TODO: implement hyperbolic attention (e.g., logmap -> euclid attn -> expmap).
        raise NotImplementedError


