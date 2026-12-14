"""Mutating notebook commands."""

import sys

from nbtool import edit, execute
from nbtool.notebook import find_index, load_notebook, save_notebook
from nbtool.notebook import get_cells


def set_source(path: str, options) -> str:
    """Replace the body of one cell."""
    notebook = load_notebook(path)
    index = find_index(notebook, options.target)
    edit.replace_source(notebook, index, _read_body(options))
    save_notebook(path, notebook)
    return 'updated cell {0}'.format(index)


def insert_cell(path: str, options) -> str:
    """Insert a cell after an anchor or at the end."""
    notebook = load_notebook(path)
    anchor = getattr(options, 'after', 'end')
    position = edit.insert_position(notebook, anchor)
    kind = 'markdown' if getattr(options, 'markdown', False) else 'code'
    edit.insert_cell(notebook, position, kind, _read_body(options))
    save_notebook(path, notebook)
    return 'inserted {0} cell at {1}'.format(kind, position)


def delete_cell(path: str, options) -> str:
    """Delete one cell."""
    notebook = load_notebook(path)
    index = find_index(notebook, options.target)
    edit.delete_cell(notebook, index)
    save_notebook(path, notebook)
    return 'deleted cell {0}'.format(index)


def move_cell(path: str, options) -> str:
    """Move a cell to another index."""
    notebook = load_notebook(path)
    index = find_index(notebook, options.target)
    edit.move_cell(notebook, index, int(options.destination))
    save_notebook(path, notebook)
    return 'moved cell {0} to {1}'.format(index, options.destination)


def clear_cells(path: str, options) -> str:
    """Clear stored outputs."""
    notebook = load_notebook(path)
    edit.clear_outputs(notebook)
    save_notebook(path, notebook)
    return 'cleared outputs'


def run_document(path: str, options) -> str:
    """Execute the notebook and keep the results."""
    execute.run_notebook(path, allow_errors=options.allow_errors)
    return 'executed {0}'.format(path)


def _read_body(options) -> str:
    source = getattr(options, 'file', '-')
    if source == '-':
        return sys.stdin.read()
    with open(source, encoding='utf-8') as stream:
        return stream.read()
