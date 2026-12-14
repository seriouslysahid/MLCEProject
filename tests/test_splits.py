"""Tests for conversation keys and the four splits."""

import numpy as np
import pytest

from nids import labels, splits
from nids.split_report import fingerprint, split_summary

TEST_SHARE = 0.3
GROUP_SHARE = 0.4


def test_conversation_key_groups_both_directions(flow_frame) -> None:
    groups = splits.conversation_key(flow_frame)
    assert groups[0] == groups[1]
    assert groups[0] == groups[2]
    assert groups[0] != groups[3]


def test_random_split_covers_every_row(flow_frame) -> None:
    target = labels.to_binary(flow_frame['Label']).to_numpy()
    train, test = splits.random_split(target, seed=7, test_size=TEST_SHARE)
    covered = sorted(np.concatenate([train, test]).tolist())
    assert covered == list(range(10))


def test_group_split_keeps_conversations_whole(flow_frame) -> None:
    groups = splits.conversation_key(flow_frame)
    train, test = splits.group_split(groups, seed=7, test_size=GROUP_SHARE)
    assert not set(groups[train]) & set(groups[test])


def test_temporal_split_uses_calendar_days(flow_frame) -> None:
    train, test = splits.temporal_split(flow_frame)
    assert train.tolist() == [0, 1, 2, 3, 4]
    assert test.tolist() == [5, 6, 7, 8, 9]


def test_leave_one_family_out_removes_the_family(flow_frame) -> None:
    families = flow_frame['Label'].map(labels.attack_family).to_numpy()
    train, test = splits.leave_one_family_out(families, 'Heartbleed')
    assert test.tolist() == [9]
    assert 'Heartbleed' not in families[train]


def test_fingerprint_is_order_independent() -> None:
    first = fingerprint(np.array([5, 1, 9]))
    second = fingerprint(np.array([9, 5, 1]))
    assert first == second


def test_summary_reports_attack_rates(flow_frame) -> None:
    target = labels.to_binary(flow_frame['Label']).to_numpy()
    train = np.array([0, 1])
    test = np.array([2, 3])
    summary = split_summary(train, test, target)
    rate = summary['test_attack_rate']
    assert summary['train_rows'] == 2
    assert rate == pytest.approx(1.0)
