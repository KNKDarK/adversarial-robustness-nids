# Reproducible workflow for the NSL-KDD adversarial-robustness study.
#
# Usage:
#   make help          # list targets
#   make all           # install deps, fetch data, run six seeds, build tables/plots, run tests
#
# `PY` defaults to a local virtualenv when one exists, otherwise the system python.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)
SEEDS ?= 42 43 44 45 46 47
DATASET_URL ?= https://codeload.github.com/defcom17/NSL_KDD/tar.gz/refs/heads/master

.PHONY: help venv data pipeline seeds plots test audit verify clean

help:
	@echo "targets:"
	@echo "  venv      create .venv and install pinned dependencies"
	@echo "  data      download NSL-KDD into data/raw/nsl_kdd/"
	@echo "  pipeline  single full pipeline run for SEED=42"
	@echo "  seeds     six-seed matrix ($(SEEDS)) + summary/tables"
	@echo "  plots     regenerate results/plots/*.png from results/seed_42.json"
	@echo "  test      run the pytest suite (37 tests)"
	@echo "  audit     check every README/slide number against results/*.json"
	@echo "  verify    plots + schema/consistency checks + tests"
	@echo "  clean     remove generated caches (keeps data/ and models_saved/)"

venv:
	python -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/pip install -r requirements.txt

data:
	mkdir -p data/raw/nsl_kdd
	curl -sL $(DATASET_URL) -o /tmp/nslkdd.tgz
	tar -xzf /tmp/nslkdd.tgz -C /tmp
	cp /tmp/NSL_KDD-master/KDDTrain+.txt /tmp/NSL_KDD-master/KDDTest+.txt data/raw/nsl_kdd/
	wc -l data/raw/nsl_kdd/*.txt

pipeline:
	$(PY) run_pipeline.py --seed 42

seeds:
	$(PY) run_pipeline.py --seeds $(SEEDS) --summarize

plots:
	$(PY) src/evaluation/generate_visualizations.py --results results/seed_42.json
	$(PY) src/evaluation/evaluate_transferability.py --results results/seed_42.json --out results/plots
	$(PY) src/evaluation/summarize_results.py

test:
	$(PY) -m pytest

audit:
	$(PY) scripts/audit_numbers.py

verify: plots audit test
	$(PY) -c "import json; s=json.load(open('results/summary.json')); print('seeds', s['seeds'], '| runs', s['n_runs'])"

clean:
	rm -rf .pytest_cache src/**/__pycache__ tests/__pycache__ __pycache__

all: venv data seeds plots test
