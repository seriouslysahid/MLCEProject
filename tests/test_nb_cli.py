"""End to end tests for the nb command line entry point."""

import subprocess
import sys
from pathlib import Path

from nbtool.notebook import cell_source, get_cells, load_notebook

ROOT = Path(__file__).resolve().parents[1]


def test_list_command_reports_cells(notebook_path: str) -> None:
    command = [sys.executable, str(ROOT / 'scripts' / 'nb.py'), notebook_path]
    completed = subprocess.run(
        command + ['list'],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert completed.returncode == 0
    assert 'code' in completed.stdout


def test_set_command_replaces_body(notebook_path: str) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / 'scripts' / 'nb.py'),
            notebook_path,
            'set',
            '1',
        ],
        input='answer = 1\n',
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert completed.returncode == 0
    assert 'updated cell 1' in completed.stdout
    document = load_notebook(notebook_path)
    assert cell_source(get_cells(document)[1]) == 'answer = 1\n'
