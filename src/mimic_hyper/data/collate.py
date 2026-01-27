from __future__ import annotations

from typing import Dict, List

import torch


def collate_batch(batch: List[Dict[str, torch.Tensor]], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """Pad a batch of variable-length sequences.

    Expected keys per item:
      - input_ids: (L,)
      - attention_mask: (L,)
      - labels: (L,) optional (for MLM)
      - label: () optional (for classification)
    """
    if not batch:
        raise ValueError("Empty batch")

    max_len = max(int(item["input_ids"].numel()) for item in batch)

    def _pad_1d(x: torch.Tensor, value: int) -> torch.Tensor:
        x = x.view(-1)
        if x.numel() == max_len:
            return x
        pad = torch.full((max_len - x.numel(),), value, dtype=x.dtype)
        return torch.cat([x, pad], dim=0)

    input_ids = torch.stack([_pad_1d(item["input_ids"], pad_id) for item in batch], dim=0)
    attention_mask = torch.stack([_pad_1d(item["attention_mask"], 0) for item in batch], dim=0)

    out: Dict[str, torch.Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}

    # MLM-style labels (token-level)
    if "labels" in batch[0]:
        out["labels"] = torch.stack([_pad_1d(item["labels"], -100) for item in batch], dim=0)

    # classification label (scalar)
    if "label" in batch[0]:
        out["label"] = torch.stack([item["label"].view(()) for item in batch], dim=0)

    return out


