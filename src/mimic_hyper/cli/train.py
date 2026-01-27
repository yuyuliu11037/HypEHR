from __future__ import annotations

import argparse
import os

import torch

from mimic_hyper.config import load_config
from mimic_hyper.data import collate_batch
from mimic_hyper.data.pyhealth_dataset import PyHealthMIMIC4InHospitalMortalityDataset, _iter_mimic4_in_hospital_mortality_examples
from mimic_hyper.data.splits import stratified_split_indices
from mimic_hyper.data.tokenizer import CodeTokenizer, Vocab
from mimic_hyper.model import HelmDMortalityModel, HelmDMortalityModelConfig, HelmDEncoderConfig, MortalityHeadConfig
from mimic_hyper.train import Trainer
from mimic_hyper.train.checkpointing import save_checkpoint


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train hyperbolic Transformer on MIMIC-IV sequences (skeleton).")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = load_config(args.config)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.data.cache_dir, exist_ok=True)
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
    train_idx, val_idx, test_idx = stratified_split_indices(
        labels,
        val_ratio=cfg.data.split.val_ratio,
        test_ratio=cfg.data.split.test_ratio,
        seed=cfg.seed,
    )

    def _subset(idxs: list[int]) -> PyHealthMIMIC4InHospitalMortalityDataset:
        return PyHealthMIMIC4InHospitalMortalityDataset(
            examples=[examples[i] for i in idxs],
            tokenizer=tokenizer,
            max_seq_len=cfg.data.max_seq_len,
        )

    train_ds = _subset(train_idx)
    val_ds = _subset(val_idx) if val_idx else None

    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_id=tokenizer.pad_id),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_batch(b, pad_id=tokenizer.pad_id),
        )
        if val_ds is not None
        else None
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    trainer = Trainer(model=model, optimizer=optimizer, device=device)
    trainer.fit(train_loader=train_loader, val_loader=val_loader, num_epochs=cfg.train.num_epochs)

    os.makedirs(cfg.train.save_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.train.save_dir, "checkpoint_last.pt")
    save_checkpoint(ckpt_path, model=model, optimizer=optimizer, extra={"config": args.config})
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()


