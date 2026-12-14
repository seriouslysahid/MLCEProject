"""Dataset auditing before any model is trained."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nids import manifest
from nids.config import RESULTS_DIR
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


def write_report(frame: pd.DataFrame, directory: str) -> None:
    """Hash the inputs and write results/audit.json."""
    candidates = Path(directory).glob('*.csv')
    paths = sorted(str(path) for path in candidates)
    report = audit_flows(frame)
    report['files'] = manifest.hash_files(paths)
    payload = json.dumps(report, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'audit.json'
    target.write_text('{0}\n'.format(payload), encoding='utf-8')
