"""Shared fixtures for the notebook editor tests."""

import pandas as pd
import pytest

from nbtool.notebook import build_cell, save_notebook

MARKDOWN = 'markdown'
CODE = 'code'
HOST_A = 'a'
HOST_B = 'b'
BENIGN = 'BENIGN'


def _kernel() -> dict:
    return {
        'name': 'python3',
        'display_name': 'Python 3',
        'language': 'python',
    }


def _document() -> dict:
    return {
        'cells': [
            build_cell(MARKDOWN, '# Probe\n'),
            build_cell(CODE, 'answer = 42\nprint(answer)\n'),
        ],
        'metadata': {'kernelspec': _kernel()},
        'nbformat': 4,
        'nbformat_minor': 5,
    }


@pytest.fixture()
def notebook_path(tmp_path) -> str:
    """Write a two cell notebook and return its path."""
    path = tmp_path / 'probe.ipynb'
    save_notebook(str(path), _document())
    return str(path)


def _flow_frame() -> pd.DataFrame:
    sources = [HOST_A, HOST_B, HOST_A, 'c', 'd', 'e', 'f', 'g', 'h', 'i']
    dst_hosts = [HOST_B, HOST_A, HOST_B, HOST_A, 'e', 'd', 'g', 'f', 'i', 'h']
    return pd.DataFrame({
        'Src IP': sources,
        'Src Port': [1, 2, 1, 3, 4, 5, 6, 7, 8, 9],
        'Dst IP': dst_hosts,
        'Dst Port': [2, 1, 2, 1, 5, 4, 7, 6, 9, 8],
        'Protocol': [6, 6, 6, 17, 17, 6, 6, 17, 17, 6],
        'Timestamp': [
            '03/07/2017 10:00:00 AM',
            '03/07/2017 10:00:01 AM',
            '03/07/2017 10:00:02 AM',
            '04/07/2017 11:00:00 AM',
            '05/07/2017 12:00:00 PM',
            '06/07/2017 01:00:00 PM',
            '06/07/2017 02:00:00 PM',
            '07/07/2017 03:00:00 PM',
            '07/07/2017 04:00:00 PM',
            '07/07/2017 05:00:00 PM',
        ],
        'Total Fwd Packet': [1, 1, 1, 2, 3, 3, 4, 4, 5, 5],
        'Total Length of Fwd Packet': [10, 10, 10, 20, 30, 30, 40, 40, 0, 0],
        'Total Length of Bwd Packet': [0, 0, 0, 5, 6, 6, 7, 7, 0, 0],
        'Flow Duration': [0, 0, 0, 100, 200, 200, 300, 300, 0, 0],
        'constant': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        'Label': [
            BENIGN,
            BENIGN,
            'DDoS',
            'PortScan',
            'DoS Hulk',
            BENIGN,
            'Web Attack - XSS',
            'Bot - Attempted',
            BENIGN,
            'Heartbleed',
        ],
    })


@pytest.fixture()
def flow_frame() -> pd.DataFrame:
    """Ten rows, five conversations, four capture days."""
    return _flow_frame()
