.PHONY: help setup-test test preflight clean

PYTHON ?= python3

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup-test: ## Install lightweight protocol and evaluation test dependencies
	$(PYTHON) -m pip install -r requirements-test.txt

test: ## Run TeleLogs protocol, evidence, and reward-audit tests
	$(PYTHON) -m pytest tests/recipes/telelogs -q

preflight: ## Check local CUDA training prerequisites
	$(PYTHON) scripts/preflight.py --backend cuda

clean: ## Remove temporary pytest caches
	rm -rf .pytest_cache
