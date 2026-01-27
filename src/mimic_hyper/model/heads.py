from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn


class MaskedCodeModelHead(nn.Module):
    """Projection head from hidden states to vocab logits (skeleton)."""

    def __init__(self, dim: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, vocab_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # TODO: if hidden is Lorentz (D+1), map to tangent or drop time-like coord.
        raise NotImplementedError


@dataclass(frozen=True)
class MortalityHeadConfig:
    space_dim: int
    pooling: Literal["cls", "mean"] = "cls"
    dropout: float = 0.0


class MortalityHead(nn.Module):
    """
    Binary classification head for in-hospital mortality.

    Expects Lorentz hidden states (B, L, D) where D = space_dim + 1.
    We map to tangent space at the origin via logmap0, then pool and classify.
    """

    def __init__(self, manifold, cfg: MortalityHeadConfig) -> None:
        super().__init__()
        self.manifold = manifold
        self.cfg = cfg
        self.drop = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(cfg.space_dim, 1)

    def _masked_mean(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C), attention_mask: (B, L) with 1=keep, 0=pad
        m = attention_mask.to(dtype=x.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        return (x * m).sum(dim=1) / denom

    def forward(self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # logmap0 returns a tangent vector in ambient coordinates; space part is (..., 1:).
        tan = self.manifold.logmap0(hidden)
        feat = tan[..., 1:]  # (B, L, space_dim)

        if self.cfg.pooling == "cls":
            pooled = feat[:, 0]
        elif self.cfg.pooling == "mean":
            if attention_mask is None:
                pooled = feat.mean(dim=1)
            else:
                pooled = self._masked_mean(feat, attention_mask)
        else:
            raise ValueError(f"Unknown pooling={self.cfg.pooling!r}")

        pooled = self.drop(pooled)
        logits = self.classifier(pooled).squeeze(-1)  # (B,)
        return logits


