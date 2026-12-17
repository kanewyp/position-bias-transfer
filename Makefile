# Recipes are TAB-indented. `make help` lists targets.
-include .env
export

.PHONY: help setup setup-gpu demo demo-real test lint fix download reproduce push-runs pull-runs

help:
	@echo "setup | setup-gpu | demo | demo-real | test | lint | fix | download | reproduce | push-runs | pull-runs"

setup:
	uv sync --extra dev --extra ml

setup-gpu:
	uv sync --all-extras

demo:
	uv run python scripts/reference_e2e.py --data toy --judge fake-first --out runs/demo/fake-first__s0/eval/toy

demo-real:
	uv run python scripts/reference_e2e.py --data arena --n-pairs 20 --judge Qwen/Qwen2.5-0.5B-Instruct --out runs/demo/base-0.5b__s0/eval/all

test:
	uv run pytest

lint:
	uv run ruff check .

fix:
	uv run ruff format .
	uv run ruff check --fix .

download:
	bash scripts/download_artifacts.sh

reproduce:
	bash scripts/reproduce_cpu.sh

push-runs:
	@test -n "$(POSBIAS_GCS_BUCKET)" || (echo "set POSBIAS_GCS_BUCKET in .env" && exit 1)
	gcloud storage rsync -r runs $(POSBIAS_GCS_BUCKET)/runs

pull-runs:
	@test -n "$(POSBIAS_GCS_BUCKET)" || (echo "set POSBIAS_GCS_BUCKET in .env" && exit 1)
	gcloud storage rsync -r $(POSBIAS_GCS_BUCKET)/runs runs
