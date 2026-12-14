"""Human readable rendering of notebook contents."""

from nbtool.notebook import cell_source, get_cells

ROW = '{0:<4} {1:<9} {2:<5} {3:<6} {4}'
HEAD_LENGTH = 64


def render_index(notebook: dict) -> str:
    """Render one row per cell."""
    rows = [
        _render_row(index, cell)
        for index, cell in enumerate(get_cells(notebook))
    ]
    return '\n'.join(rows)


def render_cell(cell: dict) -> str:
    """Render the exact source of one cell."""
    return cell_source(cell).rstrip('\n')


def _render_row(index: int, cell: dict) -> str:
    count = cell.get('execution_count') or '-'
    outputs = len(cell.get('outputs', ()))
    return ROW.format(index, cell['cell_type'], count, outputs, _head(cell))


def _head(cell: dict) -> str:
    source = cell_source(cell).strip()
    if not source:
        return '(empty)'
    return source.split('\n')[0][:HEAD_LENGTH]
