"""Notebook structural checks."""

import nbformat

from nbtool.notebook import get_cells


def validate_document(notebook: dict) -> None:
    """Raise when the document breaks the nbformat schema."""
    nbformat.validate(nbformat.from_dict(notebook))


def check_execution_order(notebook: dict) -> list[str]:
    """Report cells that were not executed from top to bottom."""
    counts = [
        cell.get('execution_count')
        for cell in get_cells(notebook)
        if cell['cell_type'] == 'code'
    ]
    numbers = [count for count in counts if count is not None]
    if numbers != sorted(numbers):
        return ['execution counts are not increasing: {0}'.format(numbers)]
    return []
