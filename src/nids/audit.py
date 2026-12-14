"""Dataset auditing before any model is trained."""

import numpy as np
import pandas as pd

from nids.labels import attack_family


def audit_flows(frame: pd.DataFrame) -> dict[str, object]:
    """Summarise size, quality and label balance of a flow frame."""
    labels = frame['Label']
    return {
        'rows': int(frame.shape[0]),
        'columns': int(frame.shape[1]),
        'duplicate_rows': int(frame.duplicated().sum()),
        'missing_values': int(frame.isna().sum().sum()),
        'infinite_values': _count_infinite(frame),
        'labels': _label_counts(labels),
        'families': _family_counts(labels),
        'first_timestamp': str(frame['Timestamp'].min()),
        'last_timestamp': str(frame['Timestamp'].max()),
    }


def _count_infinite(frame: pd.DataFrame) -> int:
    numbers = frame.select_dtypes(include='number')
    return sum(
        int(np.isinf(numbers[name]).sum())
        for name in numbers.columns
    )


def _label_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts()
    return {str(name): int(count) for name, count in counts.items()}


def _family_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.map(attack_family).value_counts()
    return {str(name): int(count) for name, count in counts.items()}
