"""Tests for notebook reading, editing and validation."""

CODE = 'code'

from nbtool import edit, render, validate
from nbtool.notebook import (
    cell_source,
    find_index,
    get_cells,
    load_notebook,
)


def test_index_lists_every_cell(notebook_path: str) -> None:
    listing = render.render_index(load_notebook(notebook_path))
    assert 'markdown' in listing
    assert CODE in listing


def test_show_returns_exact_source(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    shown = render.render_cell(get_cells(document)[1])
    assert 'answer = 42' in shown


def test_set_replaces_source_and_clears_outputs(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    cell = get_cells(document)[1]
    cell['outputs'] = [
        {'output_type': 'stream', 'name': 'stdout', 'text': ['42\n']},
    ]
    edit.replace_source(document, 1, 'answer = 7\n')
    assert cell_source(cell) == 'answer = 7\n'
    assert cell['outputs'] == []
    assert cell['execution_count'] is None


def test_insert_after_anchor(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    position = edit.insert_position(document, '0')
    edit.insert_cell(document, position, CODE, 'added = True\n')
    kinds = [cell['cell_type'] for cell in get_cells(document)]
    assert kinds == ['markdown', CODE, CODE]


def test_delete_removes_one_cell(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    removed = edit.delete_cell(document, 0)
    assert removed['cell_type'] == 'markdown'
    assert len(get_cells(document)) == 1


def test_find_index_accepts_id(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    cell_id = get_cells(document)[1]['id']
    assert find_index(document, cell_id) == 1


def test_validate_accepts_saved_document(notebook_path: str) -> None:
    document = load_notebook(notebook_path)
    validate.validate_document(document)
    assert validate.check_execution_order(document) == []
