"""Tables rendered from stored results."""

import json

import pandas as pd

from nids.config import METRICS_DIR, RESULTS_DIR

BEGIN = '<!-- BEGIN RESULTS -->'
END = '<!-- END RESULTS -->'
ENCODING = 'utf-8'
PROTOCOL = 'protocol'
TEST_ROWS = 'test_rows'
RECALL = 'recall'
FIRST = 'E1'
SECOND = 'E2'
THIRD = 'E3'
MODEL_ORDER = ('dummy', 'logistic', 'sgd', 'pca_logistic', 'forest')
PROTOCOLS = (FIRST, SECOND, THIRD)


def audit_frame() -> pd.DataFrame:
    """One row describing the cleaned dataset."""
    audit = json.loads(
        (RESULTS_DIR / 'audit.json').read_text(encoding=ENCODING),
    )
    keys = (
        'rows',
        'columns',
        'duplicate_rows',
        'missing_values',
        'infinite_values',
    )
    return pd.DataFrame([{key: audit[key] for key in keys}])


def split_frame() -> pd.DataFrame:
    """Train and test sizes for the three pairwise splits."""
    splits = json.loads(
        (RESULTS_DIR / 'splits.json').read_text(encoding=ENCODING),
    )
    rows = [
        {
            'split': name,
            'train_rows': entry['train_rows'],
            TEST_ROWS: entry[TEST_ROWS],
            'attack_rate_train': round(entry['train_attack_rate'], 3),
            'shared_conversations': entry['group_overlap'],
        }
        for name, entry in splits['splits'].items()
        if name in PROTOCOLS
    ]
    return pd.DataFrame(rows).sort_values('split').reset_index(drop=True)


def pairwise_frame() -> pd.DataFrame:
    """F1 per model and split."""
    table = {name: {} for name in MODEL_ORDER}
    for path in sorted(METRICS_DIR.glob('*.json')):
        record = json.loads(path.read_text(encoding=ENCODING))
        if record[PROTOCOL] in PROTOCOLS:
            f1 = record['metrics']['f1']
            table[record['model']][record[PROTOCOL]] = f1
    return pd.DataFrame(table).T[list(PROTOCOLS)].round(3)


def operating_frame() -> pd.DataFrame:
    """TPR at one percent false positive rate for E1 and E3."""
    table = {name: {} for name in MODEL_ORDER}
    for path in sorted(METRICS_DIR.glob('*.json')):
        record = json.loads(path.read_text(encoding=ENCODING))
        if record[PROTOCOL] in (FIRST, THIRD):
            tpr = record['metrics']['tpr_at_1pct_fpr']
            table[record['model']][record[PROTOCOL]] = tpr
    return pd.DataFrame(table).T[[FIRST, THIRD]].round(3)


def family_frame() -> pd.DataFrame:
    """Recall per held-out family, sorted from worst to best."""
    rows = []
    for path in sorted(METRICS_DIR.glob('*.json')):
        record = json.loads(path.read_text(encoding=ENCODING))
        if record[PROTOCOL] == 'E4':
            rows.append({
                'family': record['family'],
                TEST_ROWS: record[TEST_ROWS],
                RECALL: round(record['metrics'][RECALL], 3),
            })
    return pd.DataFrame(rows).sort_values(RECALL).reset_index(drop=True)


def render_readme() -> str:
    """Render the two result tables as markdown."""
    pairwise = pairwise_frame()
    families = family_frame()
    lines = ['### Same-week performance', '']
    lines.append('| Model | E1 F1 | E2 F1 | E3 F1 |')
    lines.append('| --- | --- | --- | --- |')
    for name, row in pairwise.iterrows():
        lines.append('| {0} | {1:.3f} | {2:.3f} | {3:.3f} |'.format(
            name, row[FIRST], row[SECOND], row[THIRD],
        ))
    lines.extend(['', '### Unseen attack families (E4)', ''])
    lines.append('| Held-out family | Test rows | Recall |')
    lines.append('| --- | --- | --- |')
    for _, row in families.iterrows():
        lines.append('| {0} | {1:,} | {2:.3f} |'.format(
            row['family'], row[TEST_ROWS], row[RECALL],
        ))
    return '\n'.join(lines)


def write_readme(path) -> None:
    """Replace the generated block inside the README."""
    text = path.read_text(encoding=ENCODING)
    start = text.index(BEGIN)
    end = text.index(END) + len(END)
    block = '{0}\n{1}\n{2}'.format(BEGIN, render_readme(), END)
    path.write_text(
        ''.join([text[:start], block, text[end:]]),
        encoding=ENCODING,
    )
