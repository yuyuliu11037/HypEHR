from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .metrics import accuracy_from_logits, binary_auc_metrics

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
        self.model.to(self.device)
        for epoch in range(num_epochs):
            self.state.epoch = epoch
            self.model.train()
            for batch in train_loader:
                loss = self.train_step(batch)
                _ = loss  # caller can log externally if desired
                self.state.step += 1

            if val_loader is not None:
                _ = self.evaluate(val_loader)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=True)

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        labels = batch["label"].to(self.device).float()

        logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_logits = []
        all_labels = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            labels = batch["label"].to(self.device).long()

            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

        logits = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0,))
        labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty((0,), dtype=torch.long)

        metrics: Dict[str, float] = {"acc": accuracy_from_logits(logits, labels)}
        metrics.update(binary_auc_metrics(logits, labels))
        return metrics


