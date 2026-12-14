"""Tests for the delta analysis."""

import pytest

from nids import analysis

PERFECT = 0.9
LOWER = 0.8
FLOOR = 0.5


def _record(protocol: str, model: str, f1: float) -> dict:
    return {
        'protocol': protocol,
        'model': model,
        'seed': 42,
        'metrics': {'f1': f1, 'roc_auc': f1, 'tpr_at_1pct_fpr': f1},
    }


def _records() -> dict:
    records = {}
    for model in analysis.MODELS:
        records['E1_{0}_42'.format(model)] = _record('E1', model, PERFECT)
        records['E2_{0}_42'.format(model)] = _record('E2', model, LOWER)
        records['E3_{0}_42'.format(model)] = _record('E3', model, FLOOR)
    records['E4_DDoS_logistic_42'] = {
        'protocol': 'E4',
        'family': 'DDoS',
        'test_rows': 10,
        'metrics': {'f1': PERFECT, 'recall': PERFECT},
    }
    return records


def test_deltas_compare_against_random_split() -> None:
    rows = analysis.deltas(_records())
    assert len(rows) == len(analysis.MODELS) * len(analysis.HONEST)
    assert rows[0]['delta_f1'] == pytest.approx(PERFECT - LOWER)


def test_family_table_is_sorted_by_recall() -> None:
    rows = analysis.family_table(_records())
    assert rows[0]['family'] == 'DDoS'
