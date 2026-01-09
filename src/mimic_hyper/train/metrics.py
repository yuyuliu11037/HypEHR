from __future__ import annotations

from typing import Dict

import torch


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> float:
    # TODO: implement masked accuracy.
    return 0.0


def aggregate_metrics(**kwargs: float) -> Dict[str, float]:
    return dict(kwargs)


