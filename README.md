# HypEHR

Hyperbolic (Lorentz/hyperboloid) Transformer for patient sequence modeling in **PyTorch**.

## Setup

- Python: 3.10+

Create a venv and install deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The loader is designed so you can map local file names into the expected schema in `src/mimic_hyper/data/mimic_iv_schema.py`.

## Commands (CLI)

Preprocess (build vocab / cached sequences):

```bash
python -m mimic_hyper.cli.preprocess --config configs/mimiciv_masked_lorentz.yaml
```

Train:

```bash
python -m mimic_hyper.cli.train --config configs/mimiciv_masked_lorentz.yaml
```

Evaluate:

```bash
python -m mimic_hyper.cli.evaluate --config configs/mimiciv_masked_lorentz.yaml
```


