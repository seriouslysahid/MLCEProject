"""Compute full metrics from stored predictions."""

import json

import numpy as np

from nids import metrics
from nids.config import METRICS_DIR, PREDICTIONS_DIR, RUNS_DIR

MARGIN_MODELS = ('sgd',)
MARGIN_THRESHOLD = 0
PROBABILITY_THRESHOLD = 0.5


def evaluate_all() -> list:
    """Evaluate every stored run and write results/metrics."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(RUNS_DIR.glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        record['metrics'] = _metrics_for(record)
        payload = json.dumps(record, indent=2, sort_keys=True)
        target = METRICS_DIR / path.name
        target.write_text('{0}\n'.format(payload), encoding='utf-8')
        records.append(record)
    return records


def _metrics_for(record: dict) -> dict:
    archive = np.load(PREDICTIONS_DIR / record['prediction_file'])
    target = archive['target']
    scores = archive['scores']
    threshold = _threshold_for(record['model'])
    summary = metrics.binary_metrics(target, scores, threshold)
    if record['protocol'] != 'E4':
        summary.update(metrics.bootstrap_f1(target, scores, threshold))
    if record['model'] not in MARGIN_MODELS:
        summary.update(metrics.calibration(target, scores))
    return summary


def _threshold_for(name: str) -> float:
    return MARGIN_THRESHOLD if name in MARGIN_MODELS else PROBABILITY_THRESHOLD
