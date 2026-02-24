"""End-to-end xG model training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmind.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="BenchMind model training pipeline")
    parser.add_argument("--model", choices=["xg", "embeddings", "all"], default="xg")
    parser.add_argument("--optuna-trials", type=int, default=None)
    parser.add_argument("--no-optuna", action="store_true", help="Skip Optuna HPO")
    args = parser.parse_args()

    settings = get_settings()

    if args.model in ("xg", "all"):
        train_xg(settings, args)

    if args.model in ("embeddings", "all"):
        train_embeddings(settings)


def train_xg(settings: object, args: argparse.Namespace) -> None:
    """Train the xG model."""
    logger.info("=== xG Model Training ===")

    # Load data
    shots_path = settings.processed_data_dir / "shots_features.parquet"
    if not shots_path.exists():
        logger.error(f"No training data at {shots_path}. Run `make seed` first.")
        sys.exit(1)

    import pandas as pd

    df = pd.read_parquet(shots_path)
    logger.info(f"Loaded {len(df):,} shots from {shots_path}")

    # Train
    from benchmind.models.xg.config import XGModelConfig
    from benchmind.models.xg.train import save_model, train_xg_model

    config = XGModelConfig()
    if args.optuna_trials:
        config.optuna_trials = args.optuna_trials

    model, feature_names, metadata = train_xg_model(
        df, config=config, run_optuna=not args.no_optuna
    )

    # Save model
    model_dir = settings.models_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, model_dir / "xg_model.json")

    # Save feature names
    (model_dir / "feature_names.txt").write_text("\n".join(feature_names))

    logger.info(f"Model saved to {model_dir}")
    logger.info(f"Metrics: {metadata['metrics']}")


def train_embeddings(settings: object) -> None:
    """Train Action2Vec and Player2Vec embeddings."""
    logger.info("=== Embedding Training ===")

    shots_path = settings.processed_data_dir / "shots_features.parquet"
    if not shots_path.exists():
        logger.error("No training data. Run `make seed` first.")
        return

    import pandas as pd

    df = pd.read_parquet(shots_path)

    # Build possession sequences for Action2Vec
    logger.info("Building Action2Vec sequences...")
    from benchmind.features.possession_features import build_game_sequences

    # This requires play-by-play data; skip if not available
    logger.info("Action2Vec training requires play-by-play data (not yet in processed data)")
    logger.info("Skipping embedding training — run after PBP data is ingested")


if __name__ == "__main__":
    main()
