"""Tests for binary metrics, calibration and intervals."""

import numpy as np
import pytest

from nids import metrics

THRESHOLD = 0.5
ROUNDS = 20
TARGET = np.array([0, 0, 1, 1])
SCORES = np.array([0.1, 0.4, 0.35, 0.8])


def test_threshold_metrics() -> None:
    summary = metrics.binary_metrics(TARGET, SCORES, THRESHOLD)
    assert summary['precision'] == 1
    assert summary['recall'] == THRESHOLD
    assert summary['f1'] == pytest.approx(2 / 3)
    assert summary['accuracy'] == pytest.approx(3 / 4)


def test_perfect_probabilities_have_zero_error() -> None:
    summary = metrics.calibration(TARGET, TARGET.astype(float))
    assert summary['brier'] == 0
    assert summary['ece'] == 0


def test_bootstrap_interval_is_ordered() -> None:
    summary = metrics.bootstrap_f1(TARGET, SCORES, THRESHOLD, rounds=ROUNDS)
    assert summary['f1_low'] <= summary['f1_high']
