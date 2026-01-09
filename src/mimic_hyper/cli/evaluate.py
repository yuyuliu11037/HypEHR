from __future__ import annotations

import argparse

from mimic_hyper.config import load_config


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained checkpoint (skeleton).")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument("--ckpt", type=str, required=False, default=None, help="Path to checkpoint.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    _ = load_config(args.config)

    # TODO: implement: load dataset + model, restore checkpoint, compute metrics.
    raise NotImplementedError("Evaluate not implemented yet.")


if __name__ == "__main__":
    main()


