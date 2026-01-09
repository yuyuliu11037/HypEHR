from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MIMICIVSchema:
    """Central place for table/column name expectations.

    You can adapt these constants to your local MIMIC-IV export.
    """

    subject_id: str = "subject_id"
    hadm_id: str = "hadm_id"
    charttime: str = "charttime"

    icd_code: str = "icd_code"
    icd_version: str = "icd_version"

    # Common tables (examples; adapt as needed)
    diagnoses_icd: str = "diagnoses_icd"
    procedures_icd: str = "procedures_icd"
    prescriptions: str = "prescriptions"


@dataclass(frozen=True)
class MIMICIVPaths:
    """User-provided file paths for relevant MIMIC-IV tables."""

    diagnoses_icd: str | None = None
    procedures_icd: str | None = None
    prescriptions: str | None = None


