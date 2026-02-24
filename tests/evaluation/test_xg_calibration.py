"""Evaluation tests for xG model calibration quality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from benchmind.models.xg.evaluate import evaluate_xg_model


class TestXGCalibration:
    """Calibration quality tests for the xG model.

    These tests verify that the model produces well-calibrated probabilities.
    They require a trained model and are intended for CI/CD evaluation.
    """

    @pytest.fixture
    def trained_model_and_data(self):
        """Create a trained model with synthetic data for calibration tests."""
        rng = np.random.default_rng(42)
        n = 2000

        # Generate features with some predictive signal
        distance = rng.uniform(5, 80, size=n)
        angle = rng.uniform(-60, 60, size=n)

        # Create a target correlated with features
        logit = -0.5 - 0.03 * distance + 0.01 * np.abs(angle)
        p = 1 / (1 + np.exp(-logit))
        y = rng.binomial(1, p)

        X = pd.DataFrame({"distance": distance, "angle": angle})
        model = xgb.XGBClassifier(
            n_estimators=50, max_depth=4, eval_metric="logloss", random_state=42
        )
        model.fit(X, y)

        return model, X, pd.Series(y)

    def test_brier_score_acceptable(self, trained_model_and_data):
        model, X, y = trained_model_and_data
        metrics = evaluate_xg_model(model, X, y)
        # Brier score should be reasonable (< 0.25 for a non-trivial model)
        assert metrics["brier_score"] < 0.25

    def test_roc_auc_above_random(self, trained_model_and_data):
        model, X, y = trained_model_and_data
        metrics = evaluate_xg_model(model, X, y)
        # AUC should be meaningfully above 0.5 (random)
        assert metrics["roc_auc"] > 0.55

    def test_predictions_in_valid_range(self, trained_model_and_data):
        model, X, _ = trained_model_and_data
        preds = model.predict_proba(X)[:, 1]
        assert np.all(preds >= 0)
        assert np.all(preds <= 1)

    def test_prediction_distribution_reasonable(self, trained_model_and_data):
        model, X, _ = trained_model_and_data
        preds = model.predict_proba(X)[:, 1]
        # Mean prediction should roughly match the base rate
        mean_pred = preds.mean()
        assert 0.01 < mean_pred < 0.50, f"Mean prediction {mean_pred} seems unreasonable"
