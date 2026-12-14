"""Reading the corrected CIC-IDS2017 CSV release."""

import pandas as pd
from pandas.api.types import is_numeric_dtype

SAMPLE_ROWS = 100


def read_flows(paths: list[str]) -> pd.DataFrame:
    """Read every CSV with narrow dtypes and concatenate the days."""
    frames = [
        pd.read_csv(path, dtype=_dtypes(path), low_memory=False)
        for path in paths
    ]
    return pd.concat(frames, ignore_index=True)


def strip_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove whitespace that the original CSVs carry in headers."""
    frame.columns = [name.strip() for name in frame.columns]
    return frame


def drop_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop byte identical rows and report how many were removed."""
    before = frame.shape[0]
    unique = frame.drop_duplicates(ignore_index=True)
    return unique, before - unique.shape[0]


def _dtypes(path: str) -> dict[str, str]:
    header = pd.read_csv(path, nrows=SAMPLE_ROWS)
    return {
        name: 'float32' if is_numeric_dtype(header[name]) else 'str'
        for name in header.columns
    }
