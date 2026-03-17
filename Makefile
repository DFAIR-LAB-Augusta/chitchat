SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

UV   ?= uv
RUFF ?= ruff
PY   ?= python
PKG  ?= chitchat

.PHONY: help sync format check lint typecheck test test-cov run main build clean preflight

help: ## Show targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

sync: ## Install/sync deps including dev group
	$(UV) sync --dev

format: ## Format code
	$(UV) run $(RUFF) format .

check: ## Lint only, no fixes
	$(UV) run $(RUFF) check .

lint: ## Format + lint with fixes
	$(UV) run $(RUFF) format .
	$(UV) run $(RUFF) check . --fix

typecheck: ## Run mypy
	$(UV) run mypy src/$(PKG)

test: ## Run tests
	$(UV) run pytest -q

test-cov: ## Run tests with coverage
	$(UV) run pytest --cov=src/$(PKG) --cov-report=term-missing

run: ## Run the package entrypoint
	$(UV) run python -m $(PKG).cli

main: ## Alias for run
	$(UV) run python -m $(PKG).cli

build: ## Build sdist/wheel
	$(UV) build

preflight: ## Build + run twine metadata checks
	$(UV) build
	uvx twine check dist/*

clean: ## Remove build and cache artifacts
	rm -rf dist build .coverage
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -prune -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete