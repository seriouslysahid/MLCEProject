"""Tests for the dataset audit summary."""

import pandas as pd

from nids.audit import audit_flows


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        'Flow Duration': [1.0, 2.0, float('inf')],
        'Flow Bytes/s': [None, 1.0, 2.0],
        'Label': ['BENIGN', 'DoS Hulk', 'BENIGN'],
        'Timestamp': ['a', 'b', 'c'],
    })


def test_quality_counts() -> None:
    report = audit_flows(_frame())
    assert report['rows'] == 3
    assert report['missing_values'] == 1
    assert report['infinite_values'] == 1


def test_label_and_family_counts() -> None:
    report = audit_flows(_frame())
    assert report['labels']['BENIGN'] == 2
    assert report['families']['DoS'] == 1
