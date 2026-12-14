"""Execute a notebook in place."""

import nbformat
from nbclient import NotebookClient


def run_notebook(
    path: str,
    timeout: int = 1800,
    allow_errors: bool = False,
) -> None:
    """Run every cell and write the results back to disk."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=timeout,
        allow_errors=allow_errors,
        kernel_name='python3',
    )
    client.execute()
    nbformat.write(notebook, path)
