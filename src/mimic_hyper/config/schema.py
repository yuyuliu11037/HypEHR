from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class SplitConfig:
    val_ratio: float = 0.1
    test_ratio: float = 0.1


@dataclass(frozen=True)
class DataConfig:
    mimic_root: str
    cache_dir: str = "artifacts/cache"
    max_seq_len: int = 512
    min_events_per_patient: int = 1
    split: SplitConfig = field(default_factory=SplitConfig)
    # PyHealth integration
    ehr_tables: List[str] = field(default_factory=list)
    pyhealth_dev: bool = False
    num_workers: int = 1
    max_patients: Optional[int] = None


@dataclass(frozen=True)
class SpecialTokens:
    pad: str = "[PAD]"
    unk: str = "[UNK]"
    mask: str = "[MASK]"
    cls: str = "[CLS]"
    visit: str = "[VISIT]"


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_min_freq: int = 1
    special_tokens: SpecialTokens = field(default_factory=SpecialTokens)


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    curvature: float = 1.0
    pooling: str = "cls"


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    lr: float = 1e-4
    num_epochs: int = 1
    log_every: int = 50
    save_dir: str = "artifacts/checkpoints"
    weight_decay: float = 0.0


@dataclass(frozen=True)
class AppConfig:
    seed: int = 1337
    device: str = "cpu"
    data: DataConfig = field(default_factory=lambda: DataConfig(mimic_root=""))
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    extra: Optional[Dict[str, object]] = None


