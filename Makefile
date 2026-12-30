.PHONY: help install pre-commit clean test test-unit test-e2e test-gate typecheck check


help: ## Show help
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install development dependencies without TensorRT
	uv sync --extra all

pre-commit: ## Run pre-commit hooks
	uv run pre-commit run --all-files

clean: ## Clean cache and temporary files
	@echo "Cleaning cache..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "mypy-report" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".gitlab-ci-local" -exec rm -rf {} + 2>/dev/null || true

test: ## Run all tests
	uv run pytest tests/ -v

test-unit: ## Run the unit suite alone: one package at a time, nothing assembled
	uv run pytest tests/unit -v

test-e2e: ## Run the end-to-end suite alone: the whole chain, assembled as a run assembles it
	uv run pytest tests -v -m e2e

test-gate: ## Run the pre-commit suite excluding tests marked slow
	uv run pytest tests -v -m "not slow"

typecheck: ## Run mypy static analysis
	uv run mypy src tests

check: typecheck test ## Run type checks and tests
