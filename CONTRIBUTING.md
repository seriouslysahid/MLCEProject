# Contributing

## Setup

```bash
make setup      # Python 3.12 environment and pinned dependencies
make pipeline   # audit, splits, fits, metrics, figures (under five minutes)
make check      # style gates and tests
```

The corrected CSVs are not committed. See [`data/README.md`](data/README.md)
for the download and the SHA256 manifest.

## Rules

1. **No hand-written numbers.** Every result table comes from `results/` via
   `scripts/render_tables.py`. If a number changes, rerun the pipeline.
2. **No `noqa`.** Fix the code instead. `flake8 --select=WPS,E999,E501` must
   report nothing on `src`, `scripts` and `tests`.
3. **Edit notebooks by cell.** Use `scripts/nb.py`:

   ```bash
   python scripts/nb.py notebook.ipynb list
   python scripts/nb.py notebook.ipynb show 4
   python scripts/nb.py notebook.ipynb set 4 --file cell.py
   python scripts/nb.py notebook.ipynb insert --after 4 --file cell.py
   ```

   Never regenerate the whole file to change one cell.
4. **Frozen protocol.** Changes to splits, models or metrics go through a new
   entry in the decision log in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).
5. **Run the checks before a pull request.**

   ```bash
   make check
   make notebook   # executes the report and validates execution order
   make tables     # confirms the README still matches the results
   ```

## Layout

- `src/nids/` — pipeline code, one concern per module.
- `scripts/` — thin command line entry points.
- `results/` — generated JSON, never edited by hand.
- `docs/` — protocol, KPI reference, limitations, results.
