"""Tests for fitting and scoring one split."""

import numpy as np

from nids import dataset, experiment, labels


def _parts(flow_frame) -> dict:
    columns = dataset.feature_columns(flow_frame)
    target = labels.to_binary(flow_frame['Label']).to_numpy(dtype='int8')
    return {
        'x': dataset.feature_matrix(flow_frame, columns),
        'y': target,
        'E1': (np.arange(6), np.arange(6, 10)),
    }


def test_fit_and_score_returns_a_record(flow_frame) -> None:
    parts = _parts(flow_frame)
    spec = {'protocol': 'E1', 'model': 'logistic', 'seed': 42}
    record, predicted, scores = experiment.fit_and_score(
        parts,
        parts['E1'],
        spec,
    )
    assert record['train_rows'] == 6
    assert record['test_rows'] == 4
    assert predicted.shape == (4,)
    assert scores.shape == (4,)
    assert 0 <= record['roc_auc'] <= 1
