"""Full evaluation suite for all BenchMind models."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmind.config import get_settings


def main() -> None:
    settings = get_settings()
    logger.info("=== BenchMind Full Evaluation ===")

    # Evaluate xG model
    evaluate_xg(settings)


def evaluate_xg(settings: object) -> None:
    """Evaluate the xG model on test data."""
    logger.info("--- xG Model Evaluation ---")

    model_path = settings.models_dir / "xg_model.json"
    features_path = settings.models_dir / "feature_names.txt"
    shots_path = settings.processed_data_dir / "shots_features.parquet"

    if not model_path.exists():
        logger.warning("No xG model found. Run `make train` first.")
        return

    if not shots_path.exists():
        logger.warning("No evaluation data found.")
        return

    import pandas as pd

    from benchmind.models.xg.evaluate import (
        evaluate_xg_model,
        get_feature_importance,
        plot_calibration_curve,
        plot_roc_curve,
    )
    from benchmind.models.xg.train import load_model

    model = load_model(model_path)
    feature_names = features_path.read_text().strip().split("\n")

    df = pd.read_parquet(shots_path)

    # Use 2024 season as test set
    if "season" in df.columns:
        test_df = df[df["season"] == "2024"]
    else:
        test_df = df.sample(frac=0.2, random_state=42)

    available_features = [f for f in feature_names if f in test_df.columns]
    X_test = test_df[available_features].fillna(0)
    y_test = test_df["goal"].astype(int)

    logger.info(f"Evaluating on {len(X_test):,} test shots")

    metrics = evaluate_xg_model(model, X_test, y_test)
    logger.info("Evaluation Results:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value}")

    # Generate plots
    output_dir = Path("docs/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict_proba(X_test)[:, 1]
    plot_calibration_curve(y_test, y_pred, save_path=str(output_dir / "xg_calibration.png"))
    plot_roc_curve(y_test, y_pred, save_path=str(output_dir / "xg_roc.png"))

    # Feature importance
    fi = get_feature_importance(model, available_features)
    logger.info("\nTop 10 Features:")
    for _, row in fi.head(10).iterrows():
        logger.info(f"  {row['rank']}. {row['feature']}: {row['importance_pct']:.1f}%")


if __name__ == "__main__":
    main()
