from __future__ import annotations

from typing import List, Sequence, Tuple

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


def stratified_split_indices(
    labels: Sequence[int],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 1337,
) -> Tuple[List[int], List[int], List[int]]:
    """Return train/val/test indices with stratification when possible."""
    n = len(labels)
    if n == 0:
        return [], [], []
    idxs = list(range(n))
    y = list(labels)
    train_idx, temp_idx = train_test_split(
        idxs,
        test_size=val_ratio + test_ratio,
        random_state=seed,
        stratify=y if len(set(y)) > 1 else None,
    )
    if not temp_idx:
        return list(train_idx), [], []
    rel_test = test_ratio / (val_ratio + test_ratio)
    y_temp = [y[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        random_state=seed,
        stratify=y_temp if len(set(y_temp)) > 1 else None,
    )
    return list(train_idx), list(val_idx), list(test_idx)


