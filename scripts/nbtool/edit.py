"""Cell level mutations that keep the document consistent."""

from nbtool.notebook import build_cell, find_index, get_cells


def replace_source(notebook: dict, index: int, body: str) -> None:
    """Replace a cell body and drop now stale results."""
    cell = get_cells(notebook)[index]
    cell['source'] = body.splitlines(keepends=True)
    if cell['cell_type'] == 'code':
        cell['outputs'] = []
        cell['execution_count'] = None


def insert_cell(notebook: dict, position: int, kind: str, body: str) -> None:
    """Insert a new cell at a zero based position."""
    get_cells(notebook).insert(position, build_cell(kind, body))


def delete_cell(notebook: dict, index: int) -> dict:
    """Remove one cell and return it."""
    return get_cells(notebook).pop(index)


def move_cell(notebook: dict, index: int, destination: int) -> None:
    """Move a cell to another zero based position."""
    cell = get_cells(notebook).pop(index)
    get_cells(notebook).insert(destination, cell)


def clear_outputs(notebook: dict, index: int | None = None) -> None:
    """Clear outputs of one cell, or of every code cell."""
    for cell in _targets(notebook, index):
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None


def insert_position(notebook: dict, anchor: str) -> int:
    """Resolve an anchor to the position right after it."""
    if anchor == 'end':
        return len(get_cells(notebook))
    return find_index(notebook, anchor) + 1


def _targets(notebook: dict, index: int | None) -> list[dict]:
    cells = notebook['cells']
    if index is None:
        return cells
    return [cells[index]]
