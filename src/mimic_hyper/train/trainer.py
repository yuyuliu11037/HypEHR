from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader


@dataclass
class TrainState:
    epoch: int = 0
    step: int = 0


class Trainer:
    """Minimal training loop skeleton (no framework dependency)."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.state = TrainState()

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None, num_epochs: int = 1) -> None:
        # TODO: implement loop.
        raise NotImplementedError

    def train_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # TODO: implement forward + loss.
        raise NotImplementedError

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        # TODO: implement evaluation.
        return {}


