"""Application configuration using pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """BenchMind application settings.

    Loaded from environment variables and .env file.
    Prefix: BENCHMIND_ (e.g., BENCHMIND_DATABASE_URL).
    """

    model_config = SettingsConfigDict(
        env_prefix="BENCHMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "BenchMind"
    debug: bool = False
    log_level: str = "INFO"

    # --- Database ---
    database_url: str = "postgresql://benchmind:benchmind@localhost:5432/benchmind"
    database_pool_size: int = 5

    # --- LLM / AI ---
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5-20250929"
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # --- Storage ---
    s3_endpoint_url: str | None = None  # MinIO for local dev
    s3_bucket_data: str = "benchmind-data"
    s3_bucket_models: str = "benchmind-models"
    s3_bucket_mlflow: str = "benchmind-mlflow"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"

    # --- MLflow ---
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "benchmind-xg"

    # --- Feature Store ---
    feast_repo_path: str = str(PROJECT_ROOT / "feast")
    feast_online_store_type: str = "sqlite"

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: str = ""  # Optional API key for authentication
    cors_origins: list[str] = Field(default=["*"])
    rate_limit: str = "100/minute"

    # --- NHL Data ---
    nhl_api_base_url: str = "https://api-web.nhle.com/v1"
    nhl_stats_api_base_url: str = "https://api.nhle.com/stats/rest/en"
    moneypuck_base_url: str = "https://moneypuck.com/moneypuck/playerData/seasonSummary"

    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    embeddings_dir: Path = PROJECT_ROOT / "data" / "embeddings"
    models_dir: Path = PROJECT_ROOT / "models"

    # --- Model Config ---
    xg_model_version: str = "latest"
    xg_optuna_trials: int = 100
    xg_cv_folds: int = 5

    # --- Embedding Config ---
    action2vec_dimensions: int = 64
    action2vec_window: int = 5
    action2vec_min_count: int = 10
    player2vec_dimensions: int = 64


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()
