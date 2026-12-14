"""Binary metrics, calibration and bootstrap intervals."""

import numpy as np
from sklearn import metrics as skm

from nids.config import RANDOM_SEED

FPR_TARGET = 0.01
ROUNDS = 15
LOW = 2.5
HIGH = 97.5
BINS = 10
MIN_CLASSES = 2
TEN_THOUSAND = 10000


def binary_metrics(
    target: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    """Compute every threshold based KPI for one run."""
    predicted = (scores >= threshold).astype('int8')
    summary = {'threshold': float(threshold)}
    summary.update(_quality(target, predicted))
    summary.update(_ranking(target, scores))
    summary.update(_errors(target, predicted))
    return summary


def calibration(target: np.ndarray, probabilities: np.ndarray) -> dict:
    """Brier score and expected calibration error over ten bins."""
    edges = np.linspace(0, 1, BINS + 1)
    digits = np.digitize(probabilities, edges) - 1
    bins = np.clip(digits, 0, BINS - 1)
    errors = [
        _bin_error(target, probabilities, bins, index)
        for index in range(BINS)
    ]
    return {
        'brier': float(skm.brier_score_loss(target, probabilities)),
        'ece': float(sum(errors)),
    }


def bootstrap_f1(
    target: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    rounds: int = ROUNDS,
    seed: int = RANDOM_SEED,
) -> dict:
    """Percentile interval for F1 from row resampling."""
    rng = np.random.default_rng(seed)
    samples = np.empty(rounds)
    for index in range(rounds):
        draw = rng.integers(0, target.size, target.size)
        samples[index] = skm.f1_score(
            target[draw],
            scores[draw] >= threshold,
            zero_division=0,
        )
    return {
        'f1_low': float(np.percentile(samples, LOW)),
        'f1_high': float(np.percentile(samples, HIGH)),
    }


def _quality(target: np.ndarray, predicted: np.ndarray) -> dict:
    summary = {
        'accuracy': float(skm.accuracy_score(target, predicted)),
        'precision': float(
            skm.precision_score(target, predicted, zero_division=0),
        ),
        'recall': float(skm.recall_score(target, predicted, zero_division=0)),
        'f1': float(skm.f1_score(target, predicted, zero_division=0)),
        'mcc': None,
    }
    if np.unique(target).size >= MIN_CLASSES:
        summary['mcc'] = float(skm.matthews_corrcoef(target, predicted))
    return summary


def _ranking(target: np.ndarray, scores: np.ndarray) -> dict:
    if np.unique(target).size < MIN_CLASSES:
        return {'roc_auc': None, 'pr_auc': None, 'tpr_at_1pct_fpr': None}
    fpr, tpr, _thresholds = skm.roc_curve(target, scores)
    return {
        'roc_auc': float(skm.roc_auc_score(target, scores)),
        'pr_auc': float(skm.average_precision_score(target, scores)),
        'tpr_at_1pct_fpr': float(np.interp(FPR_TARGET, fpr, tpr)),
    }


def _errors(target: np.ndarray, predicted: np.ndarray) -> dict:
    tn, fp, fn, tp = skm.confusion_matrix(
        target,
        predicted,
        labels=[0, 1],
    ).ravel()
    return {
        'fpr': float(fp / max(fp + tn, 1)),
        'fnr': float(fn / max(fn + tp, 1)),
        'fp_per_10k': float(fp / target.size * TEN_THOUSAND),
    }


def _bin_error(
    target: np.ndarray,
    probabilities: np.ndarray,
    bins: np.ndarray,
    index: int,
) -> float:
    mask = bins == index
    if not mask.any():
        return 0
    share = float(mask.mean())
    confidence = probabilities[mask].mean()
    accuracy = target[mask].mean()
    return share * float(abs(confidence - accuracy))
