"""Data pipeline for MIMIC-IV codes-only sequence modeling.

Note: this package uses optional heavy dependencies (e.g., torch, pandas). To keep
imports lightweight, we expose key symbols via lazy imports.
"""

from importlib import import_module
from typing import Any

__all__ = [
    "MIMICIVPaths",
    "MIMICIVReader",
    "CodeTokenizer",
    "PatientEvent",
    "PatientSequence",
    "PatientSequenceBuilder",
    "MIMICSequenceDataset",
    "PyHealthMIMIC4InHospitalMortalityDataset",
    "collate_batch",
    "patient_splits",
]


def __getattr__(name: str) -> Any:
    if name == "MIMICIVPaths":
        return import_module(".mimic_iv_schema", __name__).MIMICIVPaths
    if name == "MIMICIVReader":
        return import_module(".readers", __name__).MIMICIVReader
    if name == "CodeTokenizer":
        return import_module(".tokenizer", __name__).CodeTokenizer
    if name in {"PatientEvent", "PatientSequence", "PatientSequenceBuilder"}:
        mod = import_module(".patient_sequence", __name__)
        return getattr(mod, name)
    if name == "MIMICSequenceDataset":
        return import_module(".dataset", __name__).MIMICSequenceDataset
    if name == "PyHealthMIMIC4InHospitalMortalityDataset":
        return import_module(".pyhealth_dataset", __name__).PyHealthMIMIC4InHospitalMortalityDataset
    if name == "collate_batch":
        return import_module(".collate", __name__).collate_batch
    if name == "patient_splits":
        return import_module(".splits", __name__).patient_splits
    raise AttributeError(name)



