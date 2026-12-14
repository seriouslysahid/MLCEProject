"""Load, save and address notebook documents."""

import json
import uuid
from typing import Any


def load_notebook(path: str) -> dict[str, Any]:
    """Read a notebook document from disk."""
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def save_notebook(path: str, notebook: dict[str, Any]) -> None:
    """Write a notebook document with Jupyter compatible formatting."""
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(notebook, stream, indent=1, ensure_ascii=False)
        stream.write('\n')


def get_cells(notebook: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the mutable cell list of a notebook."""
    return notebook['cells']


def cell_source(cell: dict[str, Any]) -> str:
    """Join the stored source lines of one cell."""
    return ''.join(cell['source'])


def build_cell(kind: str, body: str) -> dict[str, Any]:
    """Create a fresh notebook cell of the given type."""
    cell = {
        'cell_type': kind,
        'id': uuid.uuid4().hex[:8],
        'metadata': {},
        'source': body.splitlines(keepends=True),
    }
    if kind == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    return cell


def find_index(notebook: dict[str, Any], target: str) -> int:
    """Resolve a cell index or a stable cell id to an index."""
    if str(target).isdigit():
        return int(target)
    for index, cell in enumerate(get_cells(notebook)):
        if cell.get('id') == target:
            return index
    raise KeyError('no cell matches {0}'.format(target))
