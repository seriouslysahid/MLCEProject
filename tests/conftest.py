"""Shared fixtures for the notebook editor tests."""

import pytest

from nbtool.notebook import build_cell, save_notebook

MARKDOWN = 'markdown'
CODE = 'code'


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
