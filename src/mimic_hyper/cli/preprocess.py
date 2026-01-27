from __future__ import annotations

import argparse
import os

from mimic_hyper.config import load_config
from mimic_hyper.data.pyhealth_dataset import _iter_mimic4_in_hospital_mortality_examples
from mimic_hyper.data.tokenizer import CodeTokenizer


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess MIMIC-IV into cached sequences and a code vocabulary.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = load_config(args.config)

    os.makedirs(cfg.data.cache_dir, exist_ok=True)
    cache_path = os.path.join(cfg.data.cache_dir, "pyhealth_inhospital_mortality_cache.pt")

    examples = list(
        _iter_mimic4_in_hospital_mortality_examples(
            ehr_root=cfg.data.mimic_root,
            ehr_tables=cfg.data.ehr_tables,
            dev=cfg.data.pyhealth_dev,
            num_workers=cfg.data.num_workers,
            max_patients=cfg.data.max_patients,
            cls_token=cfg.tokenizer.special_tokens.cls,
            visit_token=cfg.tokenizer.special_tokens.visit,
        )
    )
    reserved = [cfg.tokenizer.special_tokens.cls, cfg.tokenizer.special_tokens.visit] + [f"[T{i}]" for i in range(256)]
    all_tokens = (tok for ex in examples for tok in ex.tokens)
    tokenizer = CodeTokenizer.build_from_tokens(
        all_tokens,
        min_freq=cfg.tokenizer.vocab_min_freq,
        pad_token=cfg.tokenizer.special_tokens.pad,
        unk_token=cfg.tokenizer.special_tokens.unk,
        mask_token=cfg.tokenizer.special_tokens.mask,
        reserved_tokens=reserved,
    )

    payload = {
        "examples": examples,
        "vocab": tokenizer.vocab,
        "max_seq_len": cfg.data.max_seq_len,
    }
    import torch

    torch.save(payload, cache_path)
    print(f"Wrote {len(examples)} examples to {cache_path}")


if __name__ == "__main__":
    main()


