"""xG model drift detection using Evidently AI.

Compares current prediction/feature distributions against training reference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import (
    DataDriftPreset,
    DataQualityPreset,
    TargetDriftPreset,
)
from evidently.report import Report
from loguru import logger


def build_column_mapping(feature_names: list[str]) -> ColumnMapping:
    """Build Evidently column mapping for shot data."""
    return ColumnMapping(
        target="is_goal",
        prediction="xg_prediction",
        numerical_features=feature_names,
    )


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    feature_names: list[str],
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a data + prediction drift report.

    Args:
        reference_data: Training data (reference distribution).
        current_data: Recent production data.
        feature_names: List of feature column names.
        output_path: Optional path to save HTML report.

    Returns:
        Dictionary with drift detection results.
    """
    column_mapping = build_column_mapping(feature_names)

    report = Report(
        metrics=[
            DataDriftPreset(),
            TargetDriftPreset(),
            DataQualityPreset(),
        ]
    )

    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(output_path))
        logger.info(f"Drift report saved to {output_path}")

    result = report.as_dict()

    # Extract key metrics
    drift_summary = {
        "dataset_drift": result.get("metrics", [{}])[0]
        .get("result", {})
        .get("dataset_drift", False),
        "n_drifted_features": result.get("metrics", [{}])[0]
        .get("result", {})
        .get("number_of_drifted_columns", 0),
        "share_drifted_features": result.get("metrics", [{}])[0]
        .get("result", {})
        .get("share_of_drifted_columns", 0.0),
    }

    logger.info(
        f"Drift report: dataset_drift={drift_summary['dataset_drift']}, "
        f"drifted_features={drift_summary['n_drifted_features']}"
    )

    return drift_summary


def check_prediction_drift(
    reference_predictions: pd.Series,
    current_predictions: pd.Series,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Check if model predictions have drifted significantly.

    Args:
        reference_predictions: Predictions on training/validation data.
        current_predictions: Recent production predictions.
        threshold: Maximum acceptable drift in mean prediction.

    Returns:
        Drift detection result.
    """
    ref_mean = reference_predictions.mean()
    cur_mean = current_predictions.mean()
    drift_magnitude = abs(cur_mean - ref_mean)

    result = {
        "reference_mean": float(ref_mean),
        "current_mean": float(cur_mean),
        "drift_magnitude": float(drift_magnitude),
        "is_drifted": drift_magnitude > threshold,
        "threshold": threshold,
    }

    if result["is_drifted"]:
        logger.warning(
            f"Prediction drift detected: {drift_magnitude:.4f} > {threshold}"
        )
    else:
        logger.info(f"No prediction drift: {drift_magnitude:.4f} <= {threshold}")

    return result
