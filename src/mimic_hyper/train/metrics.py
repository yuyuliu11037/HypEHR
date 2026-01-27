from __future__ import annotations

from typing import Dict

import torch


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> float:
    probs = torch.sigmoid(logits.detach())
    preds = (probs >= 0.5).to(labels.dtype)
    return float((preds == labels).float().mean().item())


def binary_auc_metrics(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """Compute AUROC and AUPRC using sklearn (if available)."""
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score  # type: ignore
    except Exception:  # pragma: no cover
        return {}

    y_true = labels.detach().cpu().numpy()
    y_score = torch.sigmoid(logits.detach()).cpu().numpy()
    out: Dict[str, float] = {}
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        pass
    try:
        out["auprc"] = float(average_precision_score(y_true, y_score))
    except Exception:
        pass
    return out


def aggregate_metrics(**kwargs: float) -> Dict[str, float]:
    return dict(kwargs)


