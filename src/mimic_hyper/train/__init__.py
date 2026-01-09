"""Training utilities (lazy exports)."""

from importlib import import_module
from typing import Any

__all__ = ["Trainer", "save_checkpoint", "load_checkpoint"]


def __getattr__(name: str) -> Any:
    if name == "Trainer":
        return import_module(".trainer", __name__).Trainer
    if name in {"save_checkpoint", "load_checkpoint"}:
        mod = import_module(".checkpointing", __name__)
        return getattr(mod, name)
    raise AttributeError(name)



