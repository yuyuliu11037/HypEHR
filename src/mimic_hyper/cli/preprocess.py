from __future__ import annotations

import argparse

from mimic_hyper.config import load_config


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preprocess MIMIC-IV into cached sequences and a code vocabulary.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = load_config(args.config)

    # TODO: implement: read tables, build sequences, build vocab, write cache artifacts.
    raise NotImplementedError(f"Preprocess not implemented yet. Loaded config for mimic_root={cfg.data.mimic_root!r}")


if __name__ == "__main__":
    main()


