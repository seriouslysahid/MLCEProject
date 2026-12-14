"""Tests for the split report builder."""

import pandas as pd

from nids import labels, split_builder


def _prepared(flow_frame: pd.DataFrame) -> pd.DataFrame:
    frame = flow_frame.copy()
    frame['attack'] = labels.to_binary(frame['Label'])
    frame['family'] = frame['Label'].map(labels.attack_family)
    return frame


def test_report_contains_every_split(flow_frame) -> None:
    report = split_builder.build_report(_prepared(flow_frame))
    assert report['rows'] == 10
    assert set(report['splits']) == {'E1', 'E2', 'E3', 'E4'}


def test_every_attack_family_gets_a_fold(flow_frame) -> None:
    report = split_builder.build_report(_prepared(flow_frame))
    folds = set(report['splits']['E4'])
    expected = {'DDoS', 'PortScan', 'DoS', 'WebAttack', 'Bot', 'Heartbleed'}
    assert folds == expected
