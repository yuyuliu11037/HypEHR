from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .helm_d_encoder import HelmDEncoder, HelmDEncoderConfig
from .heads import MortalityHead, MortalityHeadConfig


@dataclass(frozen=True)
class HelmDMortalityModelConfig:
    encoder: HelmDEncoderConfig
    head: MortalityHeadConfig


class HelmDMortalityModel(nn.Module):
    def __init__(self, cfg: HelmDMortalityModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = HelmDEncoder(cfg.encoder)
        self.head = MortalityHead(self.encoder.manifold_out, cfg.head)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.head(hidden, attention_mask=attention_mask)
        return logits

