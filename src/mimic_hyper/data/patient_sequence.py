from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from .readers import MIMICIVTables
from .mimic_iv_schema import MIMICIVSchema


@dataclass(frozen=True)
class PatientEvent:
    subject_id: int
    time: Optional[pd.Timestamp]
    code: str
    code_type: str


@dataclass(frozen=True)
class PatientSequence:
    subject_id: int
    events: List[PatientEvent]


class PatientSequenceBuilder:
    """Build patient-level time-ordered sequences of discrete code events."""

    def __init__(self, schema: Optional[MIMICIVSchema] = None) -> None:
        self.schema = schema or MIMICIVSchema()

    def build(self, tables: MIMICIVTables) -> List[PatientSequence]:
        # TODO: implement: gather events from tables, normalize code strings, sort by time.
        return []

    def iter_events(self, tables: MIMICIVTables) -> Iterable[PatientEvent]:
        # TODO: implement a streaming event iterator to avoid large memory.
        return iter(())


