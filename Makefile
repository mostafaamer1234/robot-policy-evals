# Common tasks. Override PY to use another interpreter, DEVICE for mps/cuda/cpu.
PY      ?= .venv/bin/python
DEVICE  ?= mps
RUNS    ?= runs

.PHONY: help venv install install-lerobot lint typecheck test test-fast smoke validate check \
        import-legacy results plan-3seed study-3seed study-gpu clean

help:
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

venv:            ## create .venv (gitignored)
	python3 -m venv .venv

install:         ## core + dev tools (no LeRobot): enough for stats, reports and most tests
	$(PY) -m pip install -e ".[dev]"

install-lerobot: ## add LeRobot 0.7.0 for training and simulation
	$(PY) -m pip install -e ".[dev,lerobot]"

lint:            ## ruff lint + format check
	$(PY) -m ruff check rpe tests
	$(PY) -m ruff format --check rpe tests

typecheck:       ## mypy
	$(PY) -m mypy rpe

test:            ## full test suite (smoke test runs only if LeRobot + dataset are present)
	$(PY) -m pytest -q

test-fast:       ## everything except the end-to-end smoke test
	$(PY) -m pytest -q -m "not smoke"

smoke:           ## end-to-end train+eval for a few steps on CPU
	$(PY) -m pytest -q -m smoke

validate:        ## validate every config
	$(PY) -m rpe validate configs/*.yaml

check: lint typecheck validate test  ## everything CI runs

import-legacy:   ## adopt the measured single-seed runs (verifies train_config.json first)
	$(PY) -m rpe import-legacy configs/data_scaling_local.yaml --runs $(RUNS)

results:         ## regenerate results/ (tables, summary.md, plots) from the measured runs
	$(PY) -m rpe analyze --config configs/data_scaling_local.yaml --runs $(RUNS) --out results
	$(PY) -m rpe plot results

plan-3seed:      ## status of every cell of the 3-seed laptop study
	$(PY) -m rpe plan configs/data_scaling_local_3seed.yaml --runs $(RUNS)

study-3seed:     ## run the 3-seed laptop study (~20 h compute on an M5 Max; resumable)
	$(PY) -m rpe run configs/data_scaling_local_3seed.yaml --device $(DEVICE) --runs $(RUNS)
	$(PY) -m rpe analyze --config configs/data_scaling_local_3seed.yaml --runs $(RUNS) --out results/three_seed
	$(PY) -m rpe plot results/three_seed

study-gpu:       ## full 30k-step, 3-seed study on a CUDA GPU
	$(PY) -m rpe run configs/data_scaling.yaml --device cuda --runs runs_gpu

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build *.egg-info
