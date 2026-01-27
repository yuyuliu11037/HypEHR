# HypEHR
## Setup

- Python: 3.10+

Create a Conda environment and install deps:

```bash
conda create -n hypehr python=3.10 -y
conda activate hypehr
pip install -r requirements.txt
pip install -e .
```

## Commands (CLI)

Preprocess:

```bash
python -m mimic_hyper.cli.preprocess
```

Train:

```bash
python -m mimic_hyper.cli.train
```

Evaluate:

```bash
python -m mimic_hyper.cli.evaluate
```


