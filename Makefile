PY := .venv/bin/python

.PHONY: setup data test

setup:
	python3.11 -m venv .venv && $(PY) -m pip install -q -e '.[dev]'

data:
	$(PY) eval/data.py

test:
	$(PY) -m pytest -q
