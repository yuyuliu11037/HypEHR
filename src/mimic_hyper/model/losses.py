from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def masked_language_modeling_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard cross-entropy MLM loss (skeleton-friendly)."""
    # logits: (B, L, V), labels: (B, L)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=ignore_index)


