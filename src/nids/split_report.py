"""Summary statistics for one train and test pair."""

import hashlib

import numpy as np


def fingerprint(indices: np.ndarray) -> str:
    """Hash the sorted test indices so a split can be compared later."""
    ordered = np.sort(np.asarray(indices, dtype='<i8'))
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def group_overlap(train_groups: np.ndarray, test_groups: np.ndarray) -> int:
    """Count conversations that appear on both sides of the cut."""
    return int(np.intersect1d(train_groups, test_groups).size)


def split_summary(
    train: np.ndarray,
    test: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    """Report sizes and attack rate for both sides."""
    return {
        'train_rows': int(train.size),
        'test_rows': int(test.size),
        'train_attack_rate': float(target[train].mean()),
        'test_attack_rate': float(target[test].mean()),
    }


def test_support(families: np.ndarray, test: np.ndarray) -> dict[str, int]:
    """Count test rows per attack family."""
    names, counts = np.unique(families[test], return_counts=True)
    return {
        str(name): int(count)
        for name, count in zip(names, counts)
    }
