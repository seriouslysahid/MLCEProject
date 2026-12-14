"""Tests for deterministic cleaning."""

import numpy as np

from nids import clean

DURATION = 'Flow Duration'


def test_infinite_values_become_missing(flow_frame) -> None:
    flow_frame[DURATION] = flow_frame[DURATION].astype(float)
    flow_frame.loc[0, DURATION] = np.inf
    cleaned = clean.replace_infinite(flow_frame)
    assert cleaned[DURATION].isna().sum() == 1


def test_constant_columns_are_dropped(flow_frame) -> None:
    dropped_frame, constants = clean.drop_constant_columns(flow_frame)
    assert constants == ['constant']
    assert 'constant' not in dropped_frame.columns


def test_rate_features_stay_finite(flow_frame) -> None:
    enriched = clean.add_rate_features(flow_frame)
    for name in ('packet_rate', 'byte_rate', 'packet_size_ratio'):
        assert np.isfinite(enriched[name].to_numpy()).all()
