# BenchMind

AI-Powered Tactical Intelligence for Hockey.

BenchMind is a full-stack analytics platform that combines an XGBoost expected goals (xG) model with LLM-powered analysis to deliver coach-readable tactical intelligence. It ingests NHL data, engineers 100+ shot-level features, explains predictions with SHAP, and surfaces insights through a multi-agent RAG system backed by Claude.

---

## Architecture Overview

```
┌──────────────┐    ┌──────────────┐    ┌──────────────────┐
│  Data Layer  │───▶│  Model Layer │───▶│  Intelligence     │
│              │    │              │    │  Layer             │
│ NHL API      │    │ XGBoost xG   │    │ RAG (pgvector)    │
│ MoneyPuck    │    │ SHAP Explain │    │ Multi-Agent Graph │
│ EDGE Stats   │    │ Action2Vec   │    │ Wordalisation     │
│ NatStatTrick │    │ Player2Vec   │    │ Claude API        │
│ Big Data Cup │    │ Optuna HPO   │    │                   │
└──────────────┘    └──────────────┘    └──────────────────┘
                                              │
                         ┌────────────────────┼────────────────┐
                         ▼                    ▼                ▼
                  ┌─────────────┐   ┌──────────────┐   ┌────────────┐
                  │ FastAPI     │   │ Streamlit    │   │ MLOps      │
                  │ REST API    │   │ Dashboard    │   │ MLflow     │
                  │ :8000       │   │ :8501        │   │ Feast      │
                  └─────────────┘   └──────────────┘   │ DVC        │
                                                       │ Evidently  │
                                                       └────────────┘
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ |
| Package Manager | Poetry |
| xG Model | XGBoost + Optuna + SHAP |
| Embeddings | Gensim (Word2Vec / Doc2Vec) |
| LLM | Claude API (Anthropic) |
| RAG | LangChain + pgvector + OpenAI embeddings |
| Agents | LangGraph (5 specialist agents) |
| API | FastAPI + Uvicorn + slowapi |
| Dashboard | Streamlit (5 pages) |
| Database | PostgreSQL 16 + pgvector |
| Object Storage | MinIO (local) / S3 (prod) |
| Experiment Tracking | MLflow |
| Feature Store | Feast |
| Data Versioning | DVC |
| Monitoring | Evidently AI |
| CI/CD | GitHub Actions |
| Containers | Docker Compose |

---

## Prerequisites

- **Python 3.11+**
- **Poetry** >= 1.8 ([install guide](https://python-poetry.org/docs/#installation))
- **Docker** & **Docker Compose** (for PostgreSQL, MinIO, MLflow)
- **API Keys** (see [Configuration](#configuration)):
  - `BENCHMIND_ANTHROPIC_API_KEY` — Claude API (narration, agents, RAG synthesis)
  - `BENCHMIND_OPENAI_API_KEY` — OpenAI embeddings (text-embedding-3-small)

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/yourusername/benchmind.git
cd benchmind

# Install all dependencies (core + ML + LLM + API + dashboard + dev + test)
make install
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys:
#   BENCHMIND_ANTHROPIC_API_KEY=sk-ant-...
#   BENCHMIND_OPENAI_API_KEY=sk-...
```

### 3. Start infrastructure

```bash
# Start PostgreSQL (pgvector), MinIO, and MLflow
make docker-up

# Verify services are running:
#   PostgreSQL  → localhost:5432
#   MinIO       → localhost:9000 (console at :9001)
#   MLflow      → localhost:5000
```

### 4. Seed data and train

```bash
# Download MoneyPuck data, engineer features, index into pgvector
make seed

# Train the xG model (add --no-optuna for fast iteration)
make train

# Build Action2Vec / Player2Vec embeddings
make embeddings
```

### 5. Run the app

```bash
# Start the API server (port 8000)
make serve

# In another terminal — start the dashboard (port 8501)
make dashboard
```

Open [http://localhost:8501](http://localhost:8501) for the dashboard or [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API docs.

---

## Configuration

All settings use the `BENCHMIND_` env prefix and are defined in [`src/benchmind/config.py`](src/benchmind/config.py). Configuration is loaded from environment variables and/or a `.env` file.

| Variable | Default | Description |
|----------|---------|-------------|
| `BENCHMIND_DATABASE_URL` | `postgresql://benchmind:benchmind@localhost:5432/benchmind` | PostgreSQL connection string |
| `BENCHMIND_ANTHROPIC_API_KEY` | — | Claude API key (required for narration + agents) |
| `BENCHMIND_ANTHROPIC_MODEL` | `claude-sonnet-4-5-20250929` | Claude model to use |
| `BENCHMIND_OPENAI_API_KEY` | — | OpenAI key (required for embeddings) |
| `BENCHMIND_OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `BENCHMIND_S3_ENDPOINT_URL` | — | MinIO endpoint for local dev (`http://localhost:9000`) |
| `BENCHMIND_MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server URL |
| `BENCHMIND_API_KEY` | — | Optional API key for endpoint auth |
| `BENCHMIND_RATE_LIMIT` | `100/minute` | API rate limit |
| `BENCHMIND_XG_OPTUNA_TRIALS` | `100` | Optuna HPO trials |
| `BENCHMIND_DEBUG` | `false` | Enable debug mode / hot reload |

See [`.env.example`](.env.example) for the full list.

---

## Project Structure

```
benchmind/
├── src/benchmind/               # Main application source
│   ├── config.py                # Pydantic Settings (env-based config)
│   ├── ingestion/               # Data source clients
│   │   ├── nhl_api.py           #   NHL API (play-by-play, schedules, stats)
│   │   ├── moneypuck.py         #   MoneyPuck shot data (CSV)
│   │   ├── edge_stats.py        #   NHL EDGE tracking stats
│   │   ├── natural_stat_trick.py#   NaturalStatTrick parser
│   │   ├── big_data_cup.py      #   Stathletes tracking data
│   │   └── orchestrator.py      #   Pipeline orchestration
│   ├── features/                # Feature engineering
│   │   ├── shot_features.py     #   100+ shot features (location, type, context)
│   │   ├── possession_features.py#  Possession chain tokenization
│   │   ├── player_features.py   #   Season-level player aggregates
│   │   ├── context_features.py  #   Score effects, momentum, schedule
│   │   └── feast_definitions.py #   Feast entity/feature view definitions
│   ├── models/                  # ML models
│   │   ├── xg/                  #   Expected goals model
│   │   │   ├── config.py        #     Model + Optuna config
│   │   │   ├── train.py         #     Training with Optuna HPO + MLflow
│   │   │   ├── evaluate.py      #     Metrics, calibration, ROC
│   │   │   └── explain.py       #     SHAP TreeExplainer
│   │   └── embeddings/          #   Action & player embeddings
│   │       ├── action2vec.py    #     Word2Vec skip-gram on play sequences
│   │       └── player2vec.py    #     Doc2Vec for player similarity
│   ├── intelligence/            # LLM-powered analysis
│   │   ├── wordalisation/       #   SHAP → natural language
│   │   │   ├── templates.py     #     Feature narrative templates
│   │   │   ├── prompts.py       #     System/user prompts
│   │   │   └── narrator.py      #     Narrator (template + Claude synthesis)
│   │   ├── rag/                 #   Retrieval-Augmented Generation
│   │   │   ├── indexer.py       #     pgvector document indexer
│   │   │   ├── retriever.py     #     Metadata-filtered retrieval
│   │   │   ├── prompts.py       #     Intent classification + synthesis prompts
│   │   │   └── query_engine.py  #     Query routing + answer synthesis
│   │   ├── agents/              #   Multi-agent tactical system
│   │   │   ├── graph.py         #     LangGraph StateGraph orchestrator
│   │   │   ├── offensive.py     #     Offensive analyst agent
│   │   │   ├── defensive.py     #     Defensive analyst agent
│   │   │   ├── special_teams.py #     Special teams analyst
│   │   │   ├── goaltending.py   #     Goaltending analyst
│   │   │   └── scout.py         #     Player scouting agent
│   │   └── finetune/            #   Fine-tuning scaffold (stub)
│   │       ├── data_prep.py     #     Training data generation (Alpaca format)
│   │       ├── train_lora.py    #     LoRA training (TODO)
│   │       └── evaluate.py      #     Evaluation metrics (TODO)
│   ├── serving/                 # FastAPI application
│   │   ├── api.py               #   App factory + lifespan
│   │   ├── schemas.py           #   Pydantic request/response models
│   │   ├── middleware.py        #   CORS, auth, rate limiting, logging
│   │   └── routes/
│   │       ├── health.py        #   GET  /api/v1/health
│   │       ├── xg.py            #   POST /api/v1/xg/predict
│   │       ├── query.py         #   POST /api/v1/query
│   │       └── scout.py         #   POST /api/v1/scout/compare, /report, etc.
│   └── visualization/           # Matplotlib/Seaborn charts
│       ├── rink.py              #   NHL rink drawing
│       ├── shot_map.py          #   Shot maps + xG heatmaps
│       ├── possession_replay.py #   Possession chain animations
│       └── player_card.py       #   Radar chart player cards
├── dashboard/                   # Streamlit application
│   ├── app.py                   #   Main entrypoint
│   ├── components/              #   Reusable widgets
│   │   ├── rink_plot.py         #     Interactive rink plot
│   │   └── chat_widget.py       #     Chat interface
│   └── pages/
│       ├── 01_shot_explorer.py  #   Shot map + manual prediction
│       ├── 02_game_analyst.py   #   Game xG flow + summaries
│       ├── 03_player_scout.py   #   Comparisons + scouting reports
│       ├── 04_ask_benchmind.py  #   Natural language chat
│       └── 05_system_health.py  #   Infrastructure monitoring
├── scripts/                     # CLI utilities
│   ├── seed_database.py         #   Download data + index pgvector
│   ├── run_training.py          #   Train xG / embeddings
│   ├── evaluate_all.py          #   Full model evaluation
│   ├── build_embeddings.py      #   Build Action2Vec / Player2Vec
│   └── generate_narratives.py   #   Generate fine-tuning JSONL
├── tests/                       # Test suite
│   ├── conftest.py              #   Shared fixtures
│   ├── unit/                    #   Fast, no external deps
│   ├── integration/             #   Requires DB / mocked services
│   └── evaluation/              #   Model quality checks
├── notebooks/                   # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_xg_model_development.ipynb
│   ├── 03_embedding_analysis.ipynb
│   ├── 04_rag_prototyping.ipynb
│   └── 05_agent_evaluation.ipynb
├── docker/                      # Container definitions
│   ├── Dockerfile.api
│   ├── Dockerfile.dashboard
│   ├── Dockerfile.training
│   └── docker-compose.yml       #   PostgreSQL + MinIO + MLflow
├── monitoring/                  # Observability
│   ├── evidently/               #   Data/prediction drift reports
│   └── alerts/                  #   Slack webhook alerting
├── mlflow/                      # MLflow server config
├── feast/                       # Feast feature store config
├── infra/                       # Infrastructure-as-Code
│   ├── k8s/                     #   Kubernetes manifests (KServe, ArgoCD)
│   └── cdk/                     #   AWS CDK stubs
├── .github/workflows/           # CI/CD
│   ├── ci.yml                   #   Lint + test on PR
│   ├── train.yml                #   Manual model training
│   └── deploy.yml               #   Docker build + deploy on merge
├── pyproject.toml               # Poetry config + tool settings
├── Makefile                     # Developer commands
├── .env.example                 # Environment variable template
└── .pre-commit-config.yaml      # Pre-commit hooks
```

---

## Development

### Make Commands

```bash
make help            # Show all available commands

# Setup
make install         # Install all dependencies
make pre-commit      # Install git pre-commit hooks

# Code quality
make lint            # Run ruff + mypy
make format          # Auto-format with black + isort + ruff

# Testing
make test            # Run all tests
make test-unit       # Unit tests only (fast, no external deps)
make test-integration  # Integration tests (needs Docker services)
make test-eval       # Model evaluation tests
make test-cov        # Tests with coverage report → htmlcov/

# Infrastructure
make docker-up       # Start PostgreSQL, MinIO, MLflow
make docker-down     # Stop all services
make docker-build    # Build Docker images

# Data & Training
make seed            # Download data + build features + index pgvector
make train           # Train xG model (Optuna HPO + MLflow)
make embeddings      # Build Action2Vec + Player2Vec
make evaluate        # Run full model evaluation
make narratives      # Generate LLM narration training data

# Run
make serve           # Start API on :8000 (hot reload)
make dashboard       # Start Streamlit on :8501

# Cleanup
make clean           # Remove build artifacts and caches
```

### Running Tests

```bash
# All tests (unit + integration + evaluation)
make test

# Only fast unit tests — no Docker services needed
make test-unit

# Integration tests — requires `make docker-up` first
make test-integration

# Model quality evaluation tests
make test-eval

# With coverage
make test-cov
# → Open htmlcov/index.html for the report
```

### Code Quality

The project uses:
- **Ruff** — linting + formatting (replaces flake8/pylint)
- **Black** — opinionated code formatting
- **isort** — import sorting
- **mypy** — static type checking with Pydantic plugin
- **pre-commit** — git hooks for all of the above

```bash
# Install hooks (run once after clone)
make pre-commit

# Manual checks
make lint    # ruff check + mypy
make format  # auto-fix formatting
```

---

## API Reference

The API runs on `http://localhost:8000` with interactive docs at `/docs` (Swagger) and `/redoc`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check + model version |
| `POST` | `/api/v1/xg/predict` | Predict xG for a shot (with SHAP explanation) |
| `POST` | `/api/v1/xg/game/{game_id}` | Get xG for all shots in a game |
| `GET` | `/api/v1/xg/explain/{shot_id}` | Get SHAP explanation for a specific shot |
| `POST` | `/api/v1/query` | Natural language analytics query |
| `POST` | `/api/v1/scout/compare` | Compare two players |
| `POST` | `/api/v1/scout/report` | Generate scouting report |
| `GET` | `/api/v1/scout/similar/{player_id}` | Find similar players via embeddings |
| `GET` | `/api/v1/scout/game/{game_id}/summary` | LLM-generated game summary |

### Example: Predict xG

```bash
curl -X POST http://localhost:8000/api/v1/xg/predict \
  -H "Content-Type: application/json" \
  -d '{
    "shot": {
      "x_coord": 72.0,
      "y_coord": 8.0,
      "shot_type": "wrist",
      "is_rebound": true,
      "strength_state": "5v5",
      "period": 2,
      "score_diff": 0
    }
  }'
```

### Example: Natural Language Query

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Who leads the Maple Leafs in expected goals this season?"}'
```

---

## Docker Compose Services

The `docker/docker-compose.yml` provides local infrastructure:

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `postgres` | `pgvector/pgvector:pg16` | 5432 | PostgreSQL with pgvector extension |
| `minio` | `minio/minio` | 9000 / 9001 | S3-compatible object storage |
| `minio-setup` | `minio/mc` | — | Creates default buckets on startup |
| `mlflow` | Custom build | 5000 | Experiment tracking + model registry |
| `api` | Custom build | 8000 | FastAPI server (profile: `full`) |
| `dashboard` | Custom build | 8501 | Streamlit dashboard (profile: `full`) |

```bash
# Core infra only (PostgreSQL + MinIO + MLflow)
make docker-up

# Full stack including API + Dashboard
docker compose -f docker/docker-compose.yml --profile full up -d

# Stop everything
make docker-down
```

MinIO console: [http://localhost:9001](http://localhost:9001) (login: `minioadmin` / `minioadmin`)
MLflow UI: [http://localhost:5000](http://localhost:5000)

---

## Training Pipeline

### xG Model

The xG model uses XGBoost with optional Optuna hyperparameter optimization:

```bash
# Full training with Optuna HPO (100 trials by default)
python scripts/run_training.py --model xg

# Quick training without HPO
python scripts/run_training.py --model xg --no-optuna

# Custom trial count
python scripts/run_training.py --model xg --optuna-trials 50
```

Training automatically logs to MLflow:
- Parameters, metrics (log-loss, ROC-AUC, Brier score)
- Model artifact (`.json`)
- Feature names
- SHAP summary plots

### Embeddings

```bash
# Build both Action2Vec and Player2Vec
python scripts/build_embeddings.py

# Or via Make
make embeddings
```

### Evaluation

```bash
# Full evaluation with calibration + ROC plots
make evaluate

# Run evaluation test suite
make test-eval
```

---

## Monitoring

### Drift Detection

Evidently AI monitors data and prediction drift:

```python
from monitoring.evidently.xg_drift_report import generate_drift_report

result = generate_drift_report(
    reference_data=training_df,
    current_data=production_df,
    feature_names=feature_names,
    output_path=Path("reports/drift.html"),
)
# result = {"dataset_drift": False, "n_drifted_features": 2, ...}
```

### Alerting

Slack webhook integration for automated alerts:

```python
from monitoring.alerts.slack_webhook import send_drift_alert

await send_drift_alert(webhook_url="https://hooks.slack.com/...", drift_result=result)
```

---

## CI/CD

### GitHub Actions Workflows

| Workflow | Trigger | Description |
|----------|---------|-------------|
| `ci.yml` | PR / push to main | Lint (ruff + mypy) → Unit tests with PostgreSQL service |
| `train.yml` | Manual dispatch | DVC pull → Model training → MLflow logging |
| `deploy.yml` | Merge to main | Docker build → Push to ECR → K8s deploy |

---

## Notebooks

Interactive notebooks for exploration and development:

| Notebook | Purpose |
|----------|---------|
| `01_data_exploration` | Raw data quality, shot distributions, coverage analysis |
| `02_xg_model_development` | Feature engineering → training → SHAP analysis walkthrough |
| `03_embedding_analysis` | Action2Vec / Player2Vec similarity and t-SNE visualization |
| `04_rag_prototyping` | RAG pipeline testing: indexing, retrieval, query routing |
| `05_agent_evaluation` | Multi-agent system routing tests and output quality evaluation |

```bash
# Start Jupyter
poetry run jupyter lab notebooks/
```

---

## License

MIT
