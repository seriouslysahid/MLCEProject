"""Figures generated from stored predictions."""

from matplotlib import pyplot as plt
import numpy as np
from sklearn import metrics as skm
from sklearn.calibration import calibration_curve

from nids.config import FIGURES_DIR, PREDICTIONS_DIR

DPI = 200
SIZE = (7, 6)
WIDE = (9, 5)
BINS = 10
ROTATION = 30
MODEL = 'model'
PROTOCOL = 'protocol'
PROBABILITY_MODELS = ('dummy', 'logistic', 'pca_logistic', 'forest')


def draw_all(records: list) -> None:
    """Draw every figure used in the report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    roc_curves(records, 'E1')
    roc_curves(records, 'E3')
    calibration_curves(records)
    family_recall(records)


def roc_curves(records: list, protocol: str) -> None:
    """Overlay the ROC curves of one split."""
    figure, axes = plt.subplots(figsize=SIZE)
    selected = [record for record in records if record[PROTOCOL] == protocol]
    for record in selected:
        _draw_roc(axes, record)
    axes.plot([0, 1], [0, 1], 'k--', label='chance')
    axes.set(
        xlabel='False positive rate',
        ylabel='True positive rate',
        title='ROC curves, split {0}'.format(protocol),
    )
    axes.legend(loc='lower right', fontsize=8)
    figure.savefig(FIGURES_DIR / 'roc_{0}.png'.format(protocol), dpi=DPI)
    plt.close(figure)


def calibration_curves(records: list) -> None:
    """Reliability diagram for the probability models on E1."""
    figure, axes = plt.subplots(figsize=SIZE)
    axes.plot([0, 1], [0, 1], 'k--', label='perfect')
    selected = [
        record for record in records
        if record[PROTOCOL] == 'E1' and record[MODEL] in PROBABILITY_MODELS
    ]
    for record in selected:
        _draw_calibration(axes, record)
    axes.set(
        xlabel='Mean predicted probability',
        ylabel='Observed attack rate',
        title='Calibration, split E1',
    )
    axes.legend(loc='upper left', fontsize=8)
    figure.savefig(FIGURES_DIR / 'calibration_e1.png', dpi=DPI)
    plt.close(figure)


def family_recall(records: list) -> None:
    """Recall per held-out family for the logistic model."""
    folds = [
        record for record in records
        if record[PROTOCOL] == 'E4' and record[MODEL] == 'logistic'
    ]
    families = [record['family'] for record in folds]
    recalls = [record['metrics']['recall'] for record in folds]
    _draw_families(families, recalls)


def _draw_roc(axes, record: dict) -> None:
    archive = np.load(PREDICTIONS_DIR / record['prediction_file'])
    fpr, tpr, _thresholds = skm.roc_curve(
        archive['target'],
        archive['scores'],
    )
    label = '{0} AUC {1:.3f}'.format(
        record[MODEL],
        record['metrics']['roc_auc'],
    )
    axes.plot(fpr, tpr, label=label)


def _draw_calibration(axes, record: dict) -> None:
    archive = np.load(PREDICTIONS_DIR / record['prediction_file'])
    observed, centres = calibration_curve(
        archive['target'],
        archive['scores'],
        n_bins=BINS,
        strategy='uniform',
    )
    axes.plot(centres, observed, marker='o', label=record[MODEL])


def _draw_families(families: list, recalls: list) -> None:
    figure, axes = plt.subplots(figsize=WIDE)
    axes.bar(families, recalls)
    axes.set(
        ylabel='Recall on the held-out family',
        title='Leave-one-family-out detection',
        ylim=(0, 1),
    )
    axes.set_xticks(np.arange(len(families)))
    axes.set_xticklabels(families, rotation=ROTATION, ha='right')
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / 'family_recall.png', dpi=DPI)
    plt.close(figure)
