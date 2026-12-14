"""Conversation keys and the four evaluation splits."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from nids.config import RANDOM_SEED, TEST_SIZE

FORWARD_COLUMNS = ('Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol')
REVERSE_COLUMNS = ('Dst IP', 'Dst Port', 'Src IP', 'Src Port', 'Protocol')
TIMESTAMP_FORMAT = '%d/%m/%Y %I:%M:%S %p'
LAST_TRAIN_DAY = 5


def conversation_key(frame: pd.DataFrame) -> np.ndarray:
    """Return one id per bidirectional five-tuple conversation."""
    forward = pd.util.hash_pandas_object(
        frame[list(FORWARD_COLUMNS)],
        index=False,
    )
    backward = pd.util.hash_pandas_object(
        frame[list(REVERSE_COLUMNS)],
        index=False,
    )
    return np.minimum(forward.to_numpy(), backward.to_numpy())


def random_split(
    target: np.ndarray,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """E1: stratified random 70/30 split."""
    positions = np.arange(target.shape[0])
    return train_test_split(
        positions,
        test_size=test_size,
        random_state=seed,
        stratify=target,
    )


def group_split(
    groups: np.ndarray,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """E2: split on whole conversations, never on rows."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )
    placeholder = np.zeros((groups.shape[0], 1))
    return next(splitter.split(placeholder, groups=groups))


def temporal_split(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """E3: Monday to Wednesday train, Thursday and Friday test."""
    days = _parse_timestamps(frame).dt.day.to_numpy()
    return np.flatnonzero(days <= LAST_TRAIN_DAY), np.flatnonzero(
        days > LAST_TRAIN_DAY,
    )


def leave_one_family_out(
    families: np.ndarray,
    family: str,
) -> tuple[np.ndarray, np.ndarray]:
    """E4: hold one attack family out of training entirely."""
    return (
        np.flatnonzero(families != family),
        np.flatnonzero(families == family),
    )


def _parse_timestamps(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame['Timestamp'], format=TIMESTAMP_FORMAT)
