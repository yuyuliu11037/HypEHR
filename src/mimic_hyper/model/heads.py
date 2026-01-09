from __future__ import annotations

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


