"""Describe the four evaluation splits."""

import json

import numpy as np

from nids import dataset, labels, split_report, splits
from nids.config import RESULTS_DIR


def write_report(report: dict) -> None:
    """Write the split report next to the other results."""
    payload = json.dumps(report, indent=2, sort_keys=True)
    target = RESULTS_DIR / 'splits.json'
    target.write_text('{0}\n'.format(payload), encoding='utf-8')


def build_report(frame) -> dict:
    """Prepare a frame and describe every split."""
    return report_from_parts(dataset.prepare_frame(frame))


def report_from_parts(parts: dict) -> dict:
    """Describe E1 to E4 from prepared arrays."""
    target = parts['y']
    groups = parts['groups']
    return {
        'rows': parts['rows'],
        'splits': {
            'E1': describe(*parts['E1'], groups, target),
            'E2': describe(*parts['E2'], groups, target),
            'E3': describe(*parts['E3'], groups, target),
            'E4': leave_out(parts['families'], groups, target),
        },
    }


def leave_out(families: np.ndarray, groups, target) -> dict:
    """Build one leave-one-family-out fold per attack family."""
    folds = {}
    for family in np.unique(families):
        if family == labels.BENIGN:
            continue
        folds[str(family)] = fold_summary(families, family, groups, target)
    return folds


def fold_summary(
    families: np.ndarray,
    family: str,
    groups,
    target,
) -> dict:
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
