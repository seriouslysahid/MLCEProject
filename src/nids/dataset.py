"""Load the dataset once and prepare arrays for modelling."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nids import clean, data, labels, splits

LOGGER = logging.getLogger(__name__)
ATTACK = 'attack'
EXCLUDED = (ATTACK, 'family')


def load_raw(directory: str) -> pd.DataFrame:
    """Read the CSV directory without changing it."""
    candidates = Path(directory).glob('*.csv')
    paths = sorted(str(path) for path in candidates)
    return data.strip_names(data.read_flows(paths))


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, label and prepare a frame for modelling."""
    frame = clean.replace_infinite(frame)
    frame, dropped = data.drop_exact_duplicates(frame)
    frame[ATTACK] = labels.to_binary(frame['Label']).to_numpy()
    frame['family'] = frame['Label'].map(labels.attack_family).to_numpy()
    LOGGER.info('dropped %s duplicates', dropped)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Use numeric flow features and drop the two target columns."""
    numbers = frame.select_dtypes(include='number').columns
    return [name for name in numbers if name not in EXCLUDED]


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Return a compact float matrix for the chosen columns."""
    return frame[columns].to_numpy(dtype='float32')


def split_indices(frame: pd.DataFrame) -> dict:
    """Build E1, E2 and E3 indices once, with the shared group keys."""
    target = frame[ATTACK].to_numpy()
    groups = splits.conversation_key(frame)
    return {
        'groups': groups,
        'E1': splits.random_split(target),
        'E2': splits.group_split(groups),
        'E3': splits.temporal_split(frame),
    }


def prepare_frame(frame: pd.DataFrame) -> dict:
    """Turn a loaded frame into arrays plus split indices."""
    parts = split_indices(frame)
    parts['x'] = feature_matrix(frame, feature_columns(frame))
    parts['y'] = frame[ATTACK].to_numpy(dtype='int8')
    parts['families'] = frame['family'].to_numpy()
    parts['rows'] = int(frame.shape[0])
    return parts




def fold_indices(parts: dict, family: str, seed: int) -> tuple:
    """Hold one family out and keep a quarter of the remaining rows."""
    train, test = splits.leave_one_family_out(parts['families'], family)
    rng = np.random.default_rng(seed)
    quarter = train.size // 4
    return np.sort(rng.choice(train, size=quarter, replace=False)), test
