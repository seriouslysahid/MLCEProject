"""Tests for label normalisation."""

import pandas as pd

from nids import labels

BENIGN = 'BENIGN'

LABELS = pd.Series([
    BENIGN,
    'DoS Hulk',
    'DoS Hulk - Attempted',
    'Web Attack - XSS',
    'Bot - Attempted',
])


def test_attempted_flows_are_benign() -> None:
    assert labels.is_benign(LABELS).tolist() == [True, False, True, False, True]


def test_binary_target() -> None:
    assert labels.to_binary(LABELS).tolist() == [0, 1, 0, 1, 0]


def test_families() -> None:
    families = [labels.attack_family(name) for name in LABELS]
    assert families == [BENIGN, 'DoS', BENIGN, 'WebAttack', BENIGN]


def test_with_targets_adds_columns() -> None:
    frame = pd.DataFrame({'Label': LABELS})
    enriched = labels.with_targets(frame)
    assert list(enriched.columns) == ['Label', 'attack', 'family']
