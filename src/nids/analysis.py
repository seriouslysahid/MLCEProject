"""Delta analysis across the four evaluation splits."""

import json

import numpy as np
from matplotlib import pyplot as plt

from nids.config import FIGURES_DIR, METRICS_DIR, RESULTS_DIR

MODELS = ('dummy', 'logistic', 'sgd', 'pca_logistic', 'forest')
HONEST = ('E2', 'E3')
METRICS = 'metrics'
PROTOCOL = 'protocol'
FAMILY = 'family'
F1 = 'f1'
DPI = 200
WIDTH = 0.35
ROTATION = 30


def load_metrics() -> dict:
    """Read every scored run into one dictionary."""
    records = {}
    for path in sorted(METRICS_DIR.glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        records[_key(record)] = record
    return records


def deltas(records: dict) -> list:
    """Compare every model against its random-split baseline."""
    rows = []
    for name in MODELS:
        base = records['E1_{0}_42'.format(name)][METRICS]
        for protocol in HONEST:
            other = records['{0}_{1}_42'.format(protocol, name)][METRICS]
            rows.append({
                'model': name,
                PROTOCOL: protocol,
                'f1_random': base[F1],
                'f1_protocol': other[F1],
                'delta_f1': base[F1] - other[F1],
                'delta_auc': base['roc_auc'] - other['roc_auc'],
                'delta_tpr': (
                    base['tpr_at_1pct_fpr'] - other['tpr_at_1pct_fpr']
                ),
            })
    return rows


def family_table(records: dict) -> list:
    """Rank held-out families by recall."""
    rows = [
        {
            FAMILY: record[FAMILY],
            'rows': record['test_rows'],
            'recall': record[METRICS]['recall'],
            'f1': record[METRICS][F1],
        }
        for record in records.values()
        if record[PROTOCOL] == 'E4'
    ]
    return sorted(rows, key=_by_recall)


def report() -> None:
    """Write results/analysis.json and the delta chart."""
    records = load_metrics()
    payload = {
        'deltas': deltas(records),
        'families': family_table(records),
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'analysis.json'
    target.write_text('{0}\n'.format(text), encoding='utf-8')
    delta_chart(records)


def delta_chart(records: dict) -> None:
    """Bar chart of the F1 removed by the temporal split."""
    removed = [
        row['delta_f1'] for row in deltas(records)
        if row[PROTOCOL] == 'E3'
    ]
    figure, axes = plt.subplots(figsize=(8, 5))
    axes.bar(MODELS, removed)
    axes.set(
        xlabel='Model',
        ylabel='F1 lost against the random split',
        title='Temporal shift removes the most performance',
    )
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / 'delta_f1.png', dpi=DPI)
    plt.close(figure)


def _key(record: dict) -> str:
    parts = [record[PROTOCOL]]
    family = record.get(FAMILY)
    if family is not None:
        parts.append(family)
    parts.append(record['model'])
    parts.append(str(record['seed']))
    return '_'.join(parts)


def _by_recall(row: dict) -> float:
    return row['recall']
