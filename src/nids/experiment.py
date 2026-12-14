"""Fit one pipeline and score one split."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from nids import models

MIN_CLASSES = 2


def fit_and_score(parts: dict, indices: tuple, spec: dict) -> tuple:
    """Fit on training rows, score test rows and build the record."""
    train, test = indices
    model = _fit(parts, train, spec)
    predicted, scores = _predict(model, parts['x'][test])
    return _record(parts, indices, predicted, scores, spec), predicted, scores


def _fit(parts: dict, train: np.ndarray, spec: dict):
    features = parts['x'][train]
    target = parts['y'][train]
    model = models.make_pipeline(spec['model'], spec['seed'])
    model.fit(features, target)
    return model


def _predict(model, features: np.ndarray) -> tuple:
    predicted = model.predict(features)
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)
        scores = np.take(probabilities, 1, axis=1)
    else:
        scores = model.decision_function(features)
    return predicted.astype('int8'), scores.astype('float32')


def _record(
    parts: dict,
    indices: tuple,
    predicted: np.ndarray,
    scores: np.ndarray,
    spec: dict,
) -> dict:
    target = parts['y'][indices[1]]
    summary = {
        'protocol': spec['protocol'],
        'model': spec['model'],
        'seed': spec['seed'],
        'train_rows': int(indices[0].size),
        'test_rows': int(target.size),
        'accuracy': float(accuracy_score(target, predicted)),
        'f1': float(f1_score(target, predicted, zero_division=0)),
        'roc_auc': _safe_auc(target, scores),
    }
    family = spec.get('family')
    if family is not None:
        summary['family'] = family
    return summary


def _safe_auc(target: np.ndarray, scores: np.ndarray) -> float | None:
    if np.unique(target).size < MIN_CLASSES:
        return None
    return float(roc_auc_score(target, scores))
