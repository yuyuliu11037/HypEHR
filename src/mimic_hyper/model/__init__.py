"""Model components (lazy exports)."""

from importlib import import_module
from typing import Any

__all__ = [
    "HelmDEncoder",
    "HelmDEncoderConfig",
    "HelmDMortalityModel",
    "HelmDMortalityModelConfig",
    "MortalityHead",
    "MortalityHeadConfig",
    "HyperbolicTokenEmbedding",
    "HyperbolicMultiheadAttention",
    "HyperbolicTransformerEncoder",
    "MaskedCodeModelHead",
    "masked_language_modeling_loss",
]


def __getattr__(name: str) -> Any:
    if name in {"HelmDEncoder", "HelmDEncoderConfig"}:
        mod = import_module(".helm_d_encoder", __name__)
        return getattr(mod, name)
    if name in {"HelmDMortalityModel", "HelmDMortalityModelConfig"}:
        mod = import_module(".mortality_model", __name__)
        return getattr(mod, name)
    if name in {"MortalityHead", "MortalityHeadConfig"}:
        mod = import_module(".heads", __name__)
        return getattr(mod, name)
    if name == "HyperbolicTokenEmbedding":
        return import_module(".embeddings", __name__).HyperbolicTokenEmbedding
    if name == "HyperbolicMultiheadAttention":
        return import_module(".attention", __name__).HyperbolicMultiheadAttention
    if name == "HyperbolicTransformerEncoder":
        return import_module(".transformer", __name__).HyperbolicTransformerEncoder
    if name == "MaskedCodeModelHead":
        return import_module(".heads", __name__).MaskedCodeModelHead
    if name == "masked_language_modeling_loss":
        return import_module(".losses", __name__).masked_language_modeling_loss
    raise AttributeError(name)



