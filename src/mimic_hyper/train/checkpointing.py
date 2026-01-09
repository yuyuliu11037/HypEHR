from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, extra: Optional[Dict[str, Any]] = None) -> None:
    # TODO: implement torch.save of state dicts.
    raise NotImplementedError


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
    # TODO: implement torch.load and restore state dicts.
    raise NotImplementedError


