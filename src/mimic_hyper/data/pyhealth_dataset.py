from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import CodeTokenizer


@dataclass(frozen=True)
class PyHealthSequenceExample:
    tokens: List[str]
    label: int


def _safe_parse_datetime(x: Any) -> Optional[datetime]:
    if x is None:
        return None
    if isinstance(x, datetime):
        return x
    if isinstance(x, str):
        # PyHealth uses "%Y-%m-%d %H:%M:%S" for many fields
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(x, fmt)
            except ValueError:
                pass
        try:
            return datetime.fromisoformat(x)
        except ValueError:
            return None
    return None


def _iter_mimic4_in_hospital_mortality_examples(
    *,
    ehr_root: str,
    ehr_tables: Sequence[str],
    dev: bool = False,
    num_workers: int = 1,
    max_patients: Optional[int] = None,
    include_code_types: Sequence[str] = ("diagnoses_icd", "procedures_icd", "prescriptions"),
    time_bin_hours: float = 6.0,
    max_time_bins: int = 256,
    cls_token: str = "[CLS]",
    visit_token: str = "[VISIT]",
    dx_prefix: str = "DX:",
    pr_prefix: str = "PR:",
    rx_prefix: str = "RX:",
) -> Iterable[PyHealthSequenceExample]:
    """
    Build per-admission samples for in-hospital mortality.

    Label: admission.hospital_expire_flag (0/1) for that admission.
    Inputs: codes within the admission, emitted as a single sequence with
    visit boundary and coarse time-bin tokens.
    """
    try:
        from pyhealth.datasets import MIMIC4Dataset  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "PyHealth is required for PyHealth-backed datasets. Install `pyhealth`."
        ) from e

    dataset = MIMIC4Dataset(ehr_root=ehr_root, ehr_tables=list(ehr_tables), dev=dev, num_workers=num_workers)

    n = 0
    for patient in dataset.iter_patients():
        if max_patients is not None and n >= max_patients:
            break

        admissions = patient.get_events(event_type="admissions")
        for adm in admissions:
            # Label is mortality within this admission.
            flag = getattr(adm, "hospital_expire_flag", 0)
            if flag not in [0, 1, "0", "1"]:
                label = 0
            else:
                label = int(flag)

            adm_start = _safe_parse_datetime(getattr(adm, "timestamp", None))
            adm_end = _safe_parse_datetime(getattr(adm, "dischtime", None))

            tokens: List[str] = [cls_token, visit_token]

            # Collect code events for this admission.
            events: List[Tuple[Optional[datetime], str]] = []

            if "diagnoses_icd" in include_code_types:
                dxs = patient.get_events(event_type="diagnoses_icd", filters=[("hadm_id", "==", adm.hadm_id)])
                for ev in dxs:
                    code = getattr(ev, "icd_code", None) or getattr(ev, "icd9_code", None)
                    if code:
                        ts = _safe_parse_datetime(getattr(ev, "timestamp", None))
                        events.append((ts, f"{dx_prefix}{code}"))

            if "procedures_icd" in include_code_types:
                prs = patient.get_events(event_type="procedures_icd", filters=[("hadm_id", "==", adm.hadm_id)])
                for ev in prs:
                    code = getattr(ev, "icd_code", None) or getattr(ev, "icd9_code", None)
                    if code:
                        ts = _safe_parse_datetime(getattr(ev, "timestamp", None))
                        events.append((ts, f"{pr_prefix}{code}"))

            if "prescriptions" in include_code_types:
                rxs = patient.get_events(event_type="prescriptions", filters=[("hadm_id", "==", adm.hadm_id)])
                for ev in rxs:
                    code = getattr(ev, "drug", None) or getattr(ev, "ndc", None)
                    if code:
                        ts = _safe_parse_datetime(getattr(ev, "timestamp", None))
                        events.append((ts, f"{rx_prefix}{code}"))

            # Sort by timestamp when available, otherwise stable.
            events.sort(key=lambda t: (t[0] is None, t[0] or datetime.min, t[1]))

            last_bin: Optional[int] = None
            for ts, tok in events:
                if ts is not None and adm_start is not None:
                    dt_hours = (ts - adm_start).total_seconds() / 3600.0
                    b = int(max(0.0, dt_hours) // time_bin_hours)
                    b = min(b, max_time_bins - 1)
                    if b != last_bin:
                        tokens.append(f"[T{b}]")
                        last_bin = b
                tokens.append(tok)

            # Skip empty admissions (no codes).
            if len(tokens) <= 2:
                continue

            yield PyHealthSequenceExample(tokens=tokens, label=label)

        n += 1


class PyHealthMIMIC4InHospitalMortalityDataset(Dataset):
    """
    Torch Dataset yielding tokenized sequences and a binary mortality label.

    Items:
      - input_ids: (L,)
      - attention_mask: (L,)
      - label: () int64
    """

    def __init__(
        self,
        examples: List[PyHealthSequenceExample],
        tokenizer: CodeTokenizer,
        max_seq_len: int = 512,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    @classmethod
    def from_pyhealth(
        cls,
        *,
        ehr_root: str,
        ehr_tables: Sequence[str],
        tokenizer: Optional[CodeTokenizer] = None,
        vocab_min_freq: int = 1,
        max_seq_len: int = 512,
        dev: bool = False,
        num_workers: int = 1,
        max_patients: Optional[int] = None,
    ) -> "PyHealthMIMIC4InHospitalMortalityDataset":
        examples = list(
            _iter_mimic4_in_hospital_mortality_examples(
                ehr_root=ehr_root,
                ehr_tables=ehr_tables,
                dev=dev,
                num_workers=num_workers,
                max_patients=max_patients,
            )
        )
        if tokenizer is None:
            reserved = ["[CLS]", "[VISIT]"] + [f"[T{i}]" for i in range(256)]
            all_tokens = (tok for ex in examples for tok in ex.tokens)
            tokenizer = CodeTokenizer.build_from_tokens(all_tokens, min_freq=vocab_min_freq, reserved_tokens=reserved)
        return cls(examples=examples, tokenizer=tokenizer, max_seq_len=max_seq_len)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        toks = ex.tokens[: self.max_seq_len]
        ids = torch.tensor(self.tokenizer.encode(toks), dtype=torch.long)
        attn = torch.ones_like(ids, dtype=torch.long)
        label = torch.tensor(int(ex.label), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": attn, "label": label}

