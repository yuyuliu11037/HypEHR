"""Lorentz/hyperboloid geometry utilities (lazy exports)."""

from importlib import import_module
from typing import Any

__all__ = ["LorentzManifold", "LorentzLinear", "LorentzLayerNorm"]


def __getattr__(name: str) -> Any:
    if name == "LorentzManifold":
        return import_module(".lorentz", __name__).LorentzManifold
    if name in {"LorentzLinear", "LorentzLayerNorm"}:
        mod = import_module(".modules", __name__)
        return getattr(mod, name)
    raise AttributeError(name)



