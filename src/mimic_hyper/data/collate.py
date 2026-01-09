from __future__ import annotations

from typing import Dict, List

import torch


def collate_batch(batch: List[Dict[str, torch.Tensor]], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """Pad a batch of variable-length sequences.

    Expected keys per item:
      - input_ids: (L,)
      - attention_mask: (L,)
      - labels: (L,) optional
    """
    # TODO: implement: pad to max length in batch.
    raise NotImplementedError


