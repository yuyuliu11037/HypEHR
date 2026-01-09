from __future__ import annotations

from typing import List, Tuple

from sklearn.model_selection import train_test_split

from .patient_sequence import PatientSequence


def patient_splits(
    sequences: List[PatientSequence],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 1337,
) -> Tuple[List[PatientSequence], List[PatientSequence], List[PatientSequence]]:
    """Split at the patient level (subject_id)."""
    # TODO: implement robust splitting (stratify if you have labels).
    if not sequences:
        return [], [], []

    train, temp = train_test_split(sequences, test_size=val_ratio + test_ratio, random_state=seed)
    if not temp:
        return train, [], []
    rel_test = test_ratio / (val_ratio + test_ratio)
    val, test = train_test_split(temp, test_size=rel_test, random_state=seed)
    return list(train), list(val), list(test)


