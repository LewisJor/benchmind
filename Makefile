.PHONY: install lint format test test-unit test-integration test-eval serve dashboard docker-up docker-down train clean help

PYTHON := python
POETRY := poetry

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install all dependencies
	$(POETRY) install --with dev,test,dashboard

lint: ## Run linters (ruff, mypy)
	$(POETRY) run ruff check src/ tests/
	$(POETRY) run mypy src/benchmind/

format: ## Format code (black, isort, ruff)
	$(POETRY) run black src/ tests/ dashboard/ scripts/
	$(POETRY) run isort src/ tests/ dashboard/ scripts/
	$(POETRY) run ruff check --fix src/ tests/

test: ## Run all tests
	$(POETRY) run pytest tests/ -v --tb=short

test-unit: ## Run unit tests only
	$(POETRY) run pytest tests/unit/ -v --tb=short

test-integration: ## Run integration tests only
	$(POETRY) run pytest tests/integration/ -v --tb=short -m integration

test-eval: ## Run evaluation tests only
	$(POETRY) run pytest tests/evaluation/ -v --tb=short -m evaluation

test-cov: ## Run tests with coverage
	$(POETRY) run pytest tests/ --cov=src/benchmind --cov-report=term-missing --cov-report=html

serve: ## Start FastAPI development server
	$(POETRY) run uvicorn benchmind.serving.api:create_app --factory --reload --host 0.0.0.0 --port 8000

dashboard: ## Start Streamlit dashboard
	$(POETRY) run streamlit run dashboard/app.py --server.port 8501

docker-up: ## Start all services with Docker Compose
	docker compose -f docker/docker-compose.yml up -d

docker-down: ## Stop all Docker Compose services
	docker compose -f docker/docker-compose.yml down

docker-build: ## Build all Docker images
	docker compose -f docker/docker-compose.yml build

train: ## Run xG model training pipeline
	$(POETRY) run python scripts/run_training.py

evaluate: ## Run full evaluation suite
	$(POETRY) run python scripts/evaluate_all.py

seed: ## Seed database with initial data
	$(POETRY) run python scripts/seed_database.py

embeddings: ## Build Action2Vec + Player2Vec embeddings
	$(POETRY) run python scripts/build_embeddings.py

narratives: ## Generate fine-tuning narrative corpus
	$(POETRY) run python scripts/generate_narratives.py

pre-commit: ## Install pre-commit hooks
	$(POETRY) run pre-commit install

clean: ## Clean build artifacts
	rm -rf dist/ build/ *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
