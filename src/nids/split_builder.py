"""Build the four evaluation splits and their audit report."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nids import clean, data, labels, split_report, splits
from nids.config import RESULTS_DIR

LOGGER = logging.getLogger(__name__)


def load_dataset(directory: str) -> pd.DataFrame:
    """Read, deduplicate and label the CSV directory."""
    candidates = Path(directory).glob('*.csv')
    paths = sorted(str(path) for path in candidates)
    frame = data.read_flows(paths)
    frame = data.strip_names(frame)
    frame, dropped = data.drop_exact_duplicates(
        clean.replace_infinite(frame),
    )
    frame, constants = clean.drop_constant_columns(frame)
    frame['attack'] = labels.to_binary(frame['Label']).to_numpy()
    frame['family'] = frame['Label'].map(labels.attack_family).to_numpy()
    LOGGER.info(
        'dropped %s duplicates and %s constant columns',
        dropped,
        len(constants),
    )
    return frame


def build_report(frame: pd.DataFrame) -> dict:
    """Describe every split for one prepared frame."""
    target = frame['attack'].to_numpy()
    groups = splits.conversation_key(frame)
    pairwise = _pairwise(frame, target, groups)
    return {
        'rows': int(frame.shape[0]),
        'splits': {
            **pairwise,
            'E4': leave_out(frame, groups, target),
        },
    }


def write_report(report: dict) -> None:
    """Write the split report next to the other results."""
    payload = json.dumps(report, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'splits.json'
    target.write_text('{0}\n'.format(payload), encoding='utf-8')


def leave_out(frame: pd.DataFrame, groups, target) -> dict:
    """Build one leave-one-family-out fold per attack family."""
    families = frame['family'].to_numpy()
    folds = {}
    for family in np.unique(families):
        if family == labels.BENIGN:
            continue
        folds[str(family)] = fold_summary(families, family, groups, target)
    return folds


def fold_summary(families, family: str, groups, target) -> dict:
    """Summarise one held-out family fold."""
    train, test = splits.leave_one_family_out(families, family)
    fold = describe(train, test, groups, target)
    fold['test_support'] = split_report.test_support(families, test)
    return fold


def describe(train, test, groups, target) -> dict:
    """Combine sizes, overlap and fingerprint for one split."""
    summary = split_report.split_summary(train, test, target)
    summary['group_overlap'] = split_report.group_overlap(
        groups[train],
        groups[test],
    )
    summary['fingerprint'] = split_report.fingerprint(test)
    return summary


def _pairwise(frame: pd.DataFrame, target, groups) -> dict:
    e1 = describe(*splits.random_split(target), groups, target)
    e2 = describe(*splits.group_split(groups), groups, target)
    e3 = describe(*splits.temporal_split(frame), groups, target)
    return {'E1': e1, 'E2': e2, 'E3': e3}
