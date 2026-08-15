# CareerLens
#
# `make help` lists everything. `make setup && make index && make demo` takes a
# clean checkout to a working system with no credentials.

.DEFAULT_GOAL := help
SHELL := /bin/bash
UV := uv

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
.PHONY: setup
setup: ## Install dependencies (including dev tools)
	$(UV) sync --all-groups

.PHONY: setup-ui
setup-ui: ## Install dependencies plus the Chainlit demo UI
	$(UV) sync --all-groups --extra ui

.PHONY: hooks
hooks: ## Install pre-commit hooks
	$(UV) run pre-commit install

# --------------------------------------------------------------------------- #
# Data and index
# --------------------------------------------------------------------------- #
.PHONY: sample
sample: ## Regenerate the committed sample corpus from the full export
	@test -f data/raw/jobs.csv || { \
		echo "data/raw/jobs.csv not found. See docs/data.md for how to obtain it."; \
		exit 1; }
	$(UV) run python scripts/make_sample.py --source data/raw/jobs.csv --size 400

.PHONY: index
index: ## Build the retrieval index from the configured corpus
	$(UV) run python scripts/build_index.py

.PHONY: index-reset
index-reset: ## Rebuild the index from scratch (required after changing the embedder)
	$(UV) run python scripts/build_index.py --reset

.PHONY: index-full
index-full: ## Index the full corpus rather than the sample
	$(UV) run python scripts/build_index.py --reset --corpus data/raw/jobs.csv

# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
.PHONY: serve
serve: ## Run the API with reload
	$(UV) run careerlens serve --reload

.PHONY: ui
ui: ## Run the Chainlit demo UI (needs `make setup-ui`)
	$(UV) run --extra ui chainlit run src/careerlens/ui/chainlit_app.py -w

.PHONY: demo
demo: ## End-to-end demo with no credentials and no cost
	CAREERLENS_LLM__PROVIDER=fake $(UV) run careerlens ask \
		"Find me senior site reliability engineering roles"

.PHONY: doctor
doctor: ## Diagnose a broken setup
	$(UV) run careerlens doctor

# --------------------------------------------------------------------------- #
# Quality
# --------------------------------------------------------------------------- #
.PHONY: lint
lint: ## Lint
	$(UV) run ruff check .

.PHONY: format
format: ## Format
	$(UV) run ruff format .

.PHONY: format-check
format-check: ## Check formatting without writing
	$(UV) run ruff format --check .

.PHONY: typecheck
typecheck: ## Type-check
	$(UV) run mypy src

.PHONY: test
test: ## Run the whole test suite
	$(UV) run pytest

.PHONY: test-unit
test-unit: ## Unit tests only (fast)
	$(UV) run pytest tests/unit -q

.PHONY: test-cov
test-cov: ## Tests with a coverage report
	$(UV) run pytest --cov --cov-report=term-missing --cov-report=xml

.PHONY: check
check: lint format-check typecheck test ## Everything CI runs

# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
.PHONY: eval
eval: ## Retrieval evaluation (deterministic, free, no credentials)
	$(UV) run python scripts/run_evals.py

.PHONY: eval-gate
eval-gate: ## Retrieval evaluation with the regression gate (CI)
	$(UV) run python scripts/run_evals.py --gate

.PHONY: eval-answers
eval-answers: ## Answer evaluation against the real provider (COSTS MONEY)
	$(UV) run python scripts/run_evals.py --answers

.PHONY: eval-answers-judge
eval-answers-judge: ## Answer evaluation with LLM-as-judge (COSTS MORE MONEY)
	$(UV) run python scripts/run_evals.py --answers --judge

.PHONY: eval-offline
eval-offline: ## Full harness against the fake provider (free; verifies plumbing)
	CAREERLENS_LLM__PROVIDER=fake $(UV) run python scripts/run_evals.py --answers

.PHONY: benchmark
benchmark: ## Retrieval ablation, parameter sweep, and latency profile
	$(UV) run python scripts/benchmark.py --all

# --------------------------------------------------------------------------- #
# Docker
# --------------------------------------------------------------------------- #
.PHONY: docker-build
docker-build: ## Build the container image
	docker build -t careerlens:$(shell git rev-parse --short HEAD 2>/dev/null || echo dev) \
	             -t careerlens:latest .

.PHONY: docker-run
docker-run: ## Run the stack with docker compose
	docker compose up --build

.PHONY: clean
clean: ## Remove caches and generated artefacts (keeps the index)
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \
		-o -name .mypy_cache -o -name '*.egg-info' \) -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf htmlcov .coverage coverage.xml

.PHONY: clean-index
clean-index: ## Delete the built index
	rm -rf chroma
