from __future__ import annotations

import argparse

import torch

from mimic_hyper.config import load_config
from mimic_hyper.geom import LorentzManifold


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train hyperbolic Transformer on MIMIC-IV sequences (skeleton).")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = load_config(args.config)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    manifold = LorentzManifold(curvature=cfg.model.curvature)

    # TODO: implement: load cached dataset, build model, trainer.fit(...)
    raise NotImplementedError(f"Train not implemented yet. device={device!r}, curvature={manifold.curvature}")


if __name__ == "__main__":
    main()


