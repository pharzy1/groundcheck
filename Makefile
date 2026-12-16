PY := .venv/bin/python

.PHONY: setup data test score eval readme demo

setup:
	python3.11 -m venv .venv && $(PY) -m pip install -q -e '.[llm,dev]'

data:            # RAGTruth at the pinned commit, with sha256 checks
	$(PY) eval/data.py

test:
	$(PY) -m pytest -q

score:           # recompute every test number from results/test/scored-claims.json + RAGTruth labels (no key, no cache)
	$(PY) eval/score.py

eval:            # replay the single test run from the LLM cache ($0, cache-only) and check every number
	$(PY) eval/reproduce.py
	$(PY) eval/posthoc_test.py > /dev/null
	$(PY) eval/plot_test.py > /dev/null
	git diff --exit-code -- results/test results/test-results-curve.png

readme:          # results table in README.md from results/test only
	$(PY) eval/readme.py

demo:            # the README demo from its committed cache ($0, no API key); output in build/
	mkdir -p build
	.venv/bin/groundcheck check --answer demo/old-faithful/answer.txt --sources demo/old-faithful/source \
		--cache-dir demo/old-faithful/cache --max-cost 0 --fail-under 0.7 \
		--json build/demo-report.json --html build/demo-report.html
