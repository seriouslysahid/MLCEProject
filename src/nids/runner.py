"""Run model grids over splits and persist every result."""

import json
import logging
import time
from itertools import product
from pathlib import Path

import numpy as np

from nids import dataset, experiment, manifest
from nids.config import PREDICTIONS_DIR, RUNS_DIR
from nids.labels import BENIGN

LOGGER = logging.getLogger(__name__)

PROTOCOL = 'protocol'
FAMILY = 'family'
MODEL = 'model'
SEED = 'seed'


def run_pairwise(
    parts: dict,
    protocols,
    names,
    seeds,
    force: bool = False,
) -> list:
    """Run every model and seed on the E1 to E3 splits."""
    jobs = [
        {PROTOCOL: protocol, MODEL: name, SEED: seed}
        for protocol, name, seed in product(protocols, names, seeds)
    ]
    return [
        _execute(parts, parts[job[PROTOCOL]], job, force)
        for job in jobs
    ]


def run_leave_out(parts: dict, names, seeds, force: bool = False) -> list:
    """Run every model and seed once per held-out attack family."""
    families = sorted(set(parts['families']) - {BENIGN})
    jobs = [
        {PROTOCOL: 'E4', FAMILY: family, MODEL: name, SEED: seed}
        for family, name, seed in product(families, names, seeds)
    ]
    return [
        _execute(
            parts,
            dataset.fold_indices(parts, job[FAMILY], job[SEED]),
            job,
            force,
        )
        for job in jobs
    ]


def save_result(
    name: str,
    record: dict,
    target: np.ndarray,
    predicted: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """Write the prediction archive and the JSON record."""
    predictions = PREDICTIONS_DIR / '{0}.npz'.format(name)
    np.savez_compressed(
        predictions,
        scores=scores,
        labels=predicted,
        target=target,
    )
    record['score_hash'] = manifest.hash_file(predictions)
    record['prediction_file'] = predictions.name
    target = RUNS_DIR / '{0}.json'.format(name)
    payload = json.dumps(record, indent=2, sort_keys=True)
    target.write_text('{0}\n'.format(payload), encoding='utf-8')
    return record


def _execute(parts: dict, indices: tuple, spec: dict, force: bool) -> dict:
    name = _run_name(spec)
    if _exists(name) and not force:
        return _load(name)
    started = time.perf_counter()
    record, predicted, scores = experiment.fit_and_score(parts, indices, spec)
    record['seconds'] = round(time.perf_counter() - started, 1)
    LOGGER.info('%s finished in %ss', name, record['seconds'])
    return save_result(name, record, parts['y'][indices[1]], predicted, scores)


def _run_name(spec: dict) -> str:
    parts = [
        spec[PROTOCOL],
        spec.get(FAMILY, ''),
        spec[MODEL],
        'seed{0}'.format(spec[SEED]),
    ]
    return '_'.join(part for part in parts if part)


def _exists(name: str) -> bool:
    return (RUNS_DIR / '{0}.json'.format(name)).is_file()


def _load(name: str) -> dict:
    target = RUNS_DIR / '{0}.json'.format(name)
    return json.loads(target.read_text(encoding='utf-8'))
