from __future__ import annotations

import argparse
import os

from mimic_hyper.config import load_config
from mimic_hyper.data import collate_batch
from mimic_hyper.data.pyhealth_dataset import PyHealthMIMIC4InHospitalMortalityDataset, _iter_mimic4_in_hospital_mortality_examples
from mimic_hyper.data.splits import stratified_split_indices
from mimic_hyper.data.tokenizer import CodeTokenizer, Vocab
from mimic_hyper.model import HelmDMortalityModel, HelmDMortalityModelConfig, HelmDEncoderConfig, MortalityHeadConfig
from mimic_hyper.train import Trainer
from mimic_hyper.train.checkpointing import load_checkpoint


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained checkpoint (skeleton).")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument("--ckpt", type=str, required=False, default=None, help="Path to checkpoint.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    import torch

    cfg = load_config(args.config)
    device = cfg.device if torch.cuda.is_available() else "cpu"

    cache_path = os.path.join(cfg.data.cache_dir, "pyhealth_inhospital_mortality_cache.pt")
    if os.path.exists(cache_path):
        payload = torch.load(cache_path, map_location="cpu")
        examples = payload["examples"]
        vocab: Vocab = payload["vocab"]
        tokenizer = CodeTokenizer(vocab=vocab)
    else:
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

    labels = [int(ex.label) for ex in examples]
    _, _, test_idx = stratified_split_indices(
        labels,
        val_ratio=cfg.data.split.val_ratio,
        test_ratio=cfg.data.split.test_ratio,
        seed=cfg.seed,
    )
    test_ds = PyHealthMIMIC4InHospitalMortalityDataset(
        examples=[examples[i] for i in test_idx],
        tokenizer=tokenizer,
        max_seq_len=cfg.data.max_seq_len,
    )

    from torch.utils.data import DataLoader

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_id=tokenizer.pad_id),
    )

    model_cfg = HelmDMortalityModelConfig(
        encoder=HelmDEncoderConfig(
            vocab_size=tokenizer.vocab_size,
            max_seq_len=cfg.data.max_seq_len,
            space_dim=cfg.model.dim,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            curvature_c=cfg.model.curvature,
            dropout=cfg.model.dropout,
            padding_idx=tokenizer.pad_id,
        ),
        head=MortalityHeadConfig(space_dim=cfg.model.dim, pooling=cfg.model.pooling, dropout=cfg.model.dropout),  # type: ignore[arg-type]
    )
    model = HelmDMortalityModel(model_cfg)

    if args.ckpt is None:
        args.ckpt = os.path.join(cfg.train.save_dir, "checkpoint_last.pt")
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    load_checkpoint(args.ckpt, model=model, optimizer=None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    trainer = Trainer(model=model, optimizer=optimizer, device=device)
    metrics = trainer.evaluate(test_loader)
    print({"ckpt": args.ckpt, **metrics})


if __name__ == "__main__":
    main()


