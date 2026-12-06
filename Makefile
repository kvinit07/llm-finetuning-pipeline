PYTHON ?= python3
VENV ?= .venv
PY ?= $(VENV)/bin/python
LLMFT ?= $(VENV)/bin/llmft
RUFF ?= $(VENV)/bin/ruff

DATA_CONFIG ?= configs/data/clinical_notes.yaml
CONFIG ?= configs/train/qwen2.5-0.5b-lora.yaml
SERVE_CONFIG ?= configs/serve/clinical.yaml
RUN ?=

.DEFAULT_GOAL := help
.PHONY: help install data tiny-models smoke train eval merge serve serve-tiny benchmark ablation small report test lint format clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install llmft with all extras
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[all,dev]"

data: ## 1. Dataset creation: build train/validation/test + dataset card
	$(LLMFT) data build --config $(DATA_CONFIG)

tiny-models: ## Build tiny random Llama 3 / Qwen2 / Mistral models (offline, no downloads)
	$(LLMFT) tiny-models --out models

smoke: tiny-models data ## Offline end-to-end: 3 families x 4 methods -> eval -> leaderboard -> merge (~2 min)
	$(LLMFT) matrix --config configs/experiments/tiny-matrix.yaml
	$(LLMFT) merge --run runs/tiny-tiny-qwen-lora

train: ## 2. Training (+ evaluation): make train CONFIG=configs/train/llama3.1-8b-qlora.yaml
	$(LLMFT) train --config $(CONFIG) --eval

eval: ## 3. Evaluation vs zero-/few-shot baselines: make eval RUN=runs/<name>
	$(LLMFT) eval --run $(RUN)

merge: ## 4a. Deployment: merge adapter into base weights: make merge RUN=runs/<name>
	$(LLMFT) merge --run $(RUN)

serve: ## 4b. Deployment: OpenAI-compatible server: make serve SERVE_CONFIG=configs/serve/clinical.yaml
	$(LLMFT) serve --config $(SERVE_CONFIG)

serve-tiny: ## Serve the two tiny smoke adapters on http://127.0.0.1:8000
	$(LLMFT) serve --config configs/serve/tiny.yaml

benchmark: data ## Llama 3.1 8B vs Qwen2.5 7B vs Mistral 7B, all QLoRA (single 24 GB GPU)
	$(LLMFT) matrix --config configs/experiments/families-qlora.yaml

ablation: data ## LoRA vs QLoRA vs DoRA vs IA3 on Qwen2.5 1.5B
	$(LLMFT) matrix --config configs/experiments/methods-ablation.yaml

small: data ## Laptop-scale family comparison (Llama 3.2 1B, Qwen2.5 0.5B/1.5B) with LoRA
	$(LLMFT) matrix --config configs/experiments/small-models.yaml

report: ## Leaderboard across every run in runs/ -> reports/leaderboard.md
	$(LLMFT) report

test: ## Run the offline test suite
	$(PY) -m pytest -q

lint: ## Ruff lint + format check
	$(RUFF) check . && $(RUFF) format --check .

format: ## Auto-format with ruff
	$(RUFF) check --fix . && $(RUFF) format .

clean: ## Remove generated artifacts (datasets, tiny models, runs, reports)
	rm -rf data/processed models runs reports/*.md reports/*.json
