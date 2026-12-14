"""Read only notebook commands."""

from nbtool import render, validate
from nbtool.notebook import find_index, get_cells, load_notebook


def list_cells(path: str, options) -> str:
    """Print one line per cell."""
    return render.render_index(load_notebook(path))


def show_cell(path: str, options) -> str:
    """Print the exact source of one cell."""
    notebook = load_notebook(path)
    index = find_index(notebook, _target(options))
    return render.render_cell(get_cells(notebook)[index])


def validate_cells(path: str, options) -> str:
    """Check the schema and the execution order."""
    notebook = load_notebook(path)
    validate.validate_document(notebook)
    warnings = validate.check_execution_order(notebook)
    return '\n'.join(warnings) if warnings else 'valid'


def _target(options) -> str:
    return options.target
