from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mimic_hyper.geom import LorentzManifold


class HyperbolicTokenEmbedding(nn.Module):
    """Token + positional embedding with Euclidean->Lorentz lift (skeleton)."""

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        max_seq_len: int,
        manifold: LorentzManifold,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.manifold = manifold

        self.token = nn.Embedding(vocab_size, dim)
        self.pos = nn.Embedding(max_seq_len, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return Lorentz points of shape (B, L, dim+1) typically."""
        # TODO: implement lift to Lorentz (d+1 dims) and manifold projection.
        raise NotImplementedError


