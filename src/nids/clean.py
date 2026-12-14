"""Deterministic cleaning that never looks at the test set."""

import numpy as np
import pandas as pd

FEATURES = (
    'Total Fwd Packet',
    'Total Length of Fwd Packet',
    'Total Length of Bwd Packet',
    'Flow Duration',
)


def replace_infinite(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn infinite feature values into missing values."""
    return frame.replace([np.inf, -np.inf], np.nan)


def drop_constant_columns(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns that carry a single value across the whole frame."""
    constants = [
        name
        for name in frame.columns
        if frame[name].nunique(dropna=False) <= 1
    ]
    return frame.drop(columns=constants), constants


def add_rate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the three rate and ratio features used by the models."""
    enriched = frame.copy()
    enriched['packet_rate'] = _ratio(
        frame['Total Fwd Packet'],
        frame['Flow Duration'],
    )
    enriched['byte_rate'] = _ratio(
        frame['Total Length of Fwd Packet'],
        frame['Flow Duration'],
    )
    enriched['packet_size_ratio'] = _ratio(
        frame['Total Length of Fwd Packet'],
        frame['Total Length of Bwd Packet'],
    )
    return enriched


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / (denominator + 1)).astype('float32')
