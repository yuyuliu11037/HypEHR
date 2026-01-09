from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .patient_sequence import PatientSequence
from .tokenizer import CodeTokenizer


@dataclass(frozen=True)
class SequenceExample:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: Optional[torch.Tensor] = None


class MIMICSequenceDataset(Dataset):
    """Dataset returning tokenized patient sequences for masked code modeling."""

    def __init__(
        self,
        sequences: List[PatientSequence],
        tokenizer: CodeTokenizer,
        max_seq_len: int = 512,
        mask_prob: float = 0.15,
    ) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.mask_prob = mask_prob

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # TODO: implement: encode codes, truncate/pad later in collate, create MLM labels.
        raise NotImplementedError


