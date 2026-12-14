PYTHON ?= .venv/bin/python
FLAKE8 ?= .venv/bin/flake8
NBQA ?= .venv/bin/nbqa
PYTEST ?= .venv/bin/pytest

.PHONY: setup lint lint-py lint-nb test check nb-list audit splits pipeline evaluate analyse tables notebook clean

setup:
	uv venv -p 3.12 .venv
	uv pip install --python $(PYTHON) -r requirements-dev.txt
	uv pip install --python $(PYTHON) --no-deps -e .

lint: lint-py lint-nb

lint-py:
	$(FLAKE8) src scripts tests --select=WPS,E999,E501

lint-nb:
	$(NBQA) flake8 notebooks --select=WPS,E999,E501

test:
	$(PYTEST)

check: lint test

nb-list:
	$(PYTHON) scripts/nb.py notebooks/nids_report.ipynb list

audit:
	$(PYTHON) scripts/data_audit.py data/cicids2017

splits:
	$(PYTHON) scripts/build_splits.py data/cicids2017

pipeline:
	$(PYTHON) scripts/run_pipeline.py data/cicids2017

evaluate:
	$(PYTHON) scripts/evaluate.py

analyse:
	$(PYTHON) scripts/analyse.py

tables:
	$(PYTHON) scripts/render_tables.py

notebook:
	$(PYTHON) scripts/nb.py notebooks/nids_report.ipynb run
	$(PYTHON) scripts/nb.py notebooks/nids_report.ipynb validate

clean:
	rm -rf .pytest_cache **/__pycache__
