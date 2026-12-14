"""Deterministic cleaning that never looks at the test set."""

import numpy as np
import pandas as pd

def replace_infinite(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn infinite feature values into missing values."""
    return frame.replace([np.inf, -np.inf], np.nan)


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
