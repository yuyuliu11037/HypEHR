from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd

from .mimic_iv_schema import MIMICIVPaths, MIMICIVSchema


@dataclass
class MIMICIVTables:
    diagnoses_icd: Optional[pd.DataFrame] = None
    procedures_icd: Optional[pd.DataFrame] = None
    prescriptions: Optional[pd.DataFrame] = None


class MIMICIVReader:
    """Loads MIMIC-IV tables from user-provided files (CSV/Parquet).

    Intended usage:
      reader = MIMICIVReader(paths=MIMICIVPaths(...))
      tables = reader.load()
    """

    def __init__(self, paths: MIMICIVPaths, schema: Optional[MIMICIVSchema] = None) -> None:
        self.paths = paths
        self.schema = schema or MIMICIVSchema()

    def load(self) -> MIMICIVTables:
        # TODO: implement real loading (CSV/Parquet) + column normalization.
        return MIMICIVTables()

    def _read_any(self, path: str) -> pd.DataFrame:
        # TODO: implement based on extension, e.g. .csv/.parquet.
        raise NotImplementedError


