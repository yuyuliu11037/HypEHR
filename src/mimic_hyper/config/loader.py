from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

from .schema import AppConfig, DataConfig, ModelConfig, SplitConfig, TokenizerConfig, TrainConfig, SpecialTokens


def load_config(path: str) -> AppConfig:
    """Load YAML into AppConfig. Minimal validation; extend as needed."""
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "PyYAML is required to load YAML configs. Install with `pip install PyYAML`."
        ) from e

    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    data_raw = raw.get("data", {}) or {}
    split_raw = data_raw.get("split", {}) or {}
    split = SplitConfig(
        val_ratio=float(split_raw.get("val_ratio", 0.1)),
        test_ratio=float(split_raw.get("test_ratio", 0.1)),
    )
    data = DataConfig(
        mimic_root=str(data_raw.get("mimic_root", "")),
        cache_dir=str(data_raw.get("cache_dir", "artifacts/cache")),
        max_seq_len=int(data_raw.get("max_seq_len", 512)),
        min_events_per_patient=int(data_raw.get("min_events_per_patient", 1)),
        split=split,
        ehr_tables=list(data_raw.get("ehr_tables", []) or []),
        pyhealth_dev=bool(data_raw.get("pyhealth_dev", False)),
        num_workers=int(data_raw.get("num_workers", 1)),
        max_patients=data_raw.get("max_patients", None),
    )

    tok_raw = raw.get("tokenizer", {}) or {}
    st_raw = tok_raw.get("special_tokens", {}) or {}
    special_tokens = SpecialTokens(
        pad=str(st_raw.get("pad", "[PAD]")),
        unk=str(st_raw.get("unk", "[UNK]")),
        mask=str(st_raw.get("mask", "[MASK]")),
        cls=str(st_raw.get("cls", "[CLS]")),
        visit=str(st_raw.get("visit", "[VISIT]")),
    )
    tokenizer = TokenizerConfig(
        vocab_min_freq=int(tok_raw.get("vocab_min_freq", 1)),
        special_tokens=special_tokens,
    )

    model_raw = raw.get("model", {}) or {}
    model = ModelConfig(
        dim=int(model_raw.get("dim", 128)),
        num_layers=int(model_raw.get("num_layers", 4)),
        num_heads=int(model_raw.get("num_heads", 4)),
        dropout=float(model_raw.get("dropout", 0.1)),
        curvature=float(model_raw.get("curvature", 1.0)),
        pooling=str(model_raw.get("pooling", "cls")),
    )

    train_raw = raw.get("train", {}) or {}
    train = TrainConfig(
        batch_size=int(train_raw.get("batch_size", 32)),
        lr=float(train_raw.get("lr", 1e-4)),
        num_epochs=int(train_raw.get("num_epochs", 1)),
        log_every=int(train_raw.get("log_every", 50)),
        save_dir=str(train_raw.get("save_dir", "artifacts/checkpoints")),
        weight_decay=float(train_raw.get("weight_decay", 0.0)),
    )

    cfg = AppConfig(
        seed=int(raw.get("seed", 1337)),
        device=str(raw.get("device", "cpu")),
        data=data,
        tokenizer=tokenizer,
        model=model,
        train=train,
        extra=_extract_extra(raw, known={"seed", "device", "data", "tokenizer", "model", "train"}),
    )
    return cfg


def _extract_extra(raw: Dict[str, Any], known: set[str]) -> Dict[str, Any]:
    return {k: v for k, v in raw.items() if k not in known}


def config_to_dict(cfg: AppConfig) -> Dict[str, Any]:
    return asdict(cfg)


