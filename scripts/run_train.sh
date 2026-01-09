#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m mimic_hyper.cli.train --config configs/mimiciv_masked_lorentz.yaml "$@"


