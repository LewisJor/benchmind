"""Tests for xG model training, evaluation, and SHAP explanation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from benchmind.models.xg.config import OPTUNA_SEARCH_SPACE, XGModelConfig
from benchmind.models.xg.evaluate import evaluate_xg_model
from benchmind.models.xg.explain import explain_shot, get_explainer
from benchmind.models.xg.train import load_model, save_model


class TestXGModelConfig:
    """Tests for model configuration."""

    def test_default_config(self):
        config = XGModelConfig()
        assert config.target_col == "is_goal"
        assert config.n_estimators > 0
        assert config.max_depth > 0

    def test_optuna_search_space(self):
        assert "max_depth" in OPTUNA_SEARCH_SPACE
        assert "learning_rate" in OPTUNA_SEARCH_SPACE
        assert "n_estimators" in OPTUNA_SEARCH_SPACE


class TestXGModelTraining:
    """Tests for model training pipeline."""

    def test_save_and_load_model(self, tmp_model_dir: Path):
        model = xgb.XGBClassifier(
            n_estimators=10, max_depth=3, use_label_encoder=False, eval_metric="logloss"
        )
        # Train on tiny data
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            {"f1": rng.standard_normal(50), "f2": rng.standard_normal(50)}
        )
        y = rng.choice([0, 1], size=50, p=[0.9, 0.1])
        model.fit(X, y)

        model_path = tmp_model_dir / "test_model.json"
        save_model(model, model_path)
        assert model_path.exists()

        loaded = load_model(model_path)
        assert isinstance(loaded, xgb.XGBClassifier)

        # Predictions should match
        orig_pred = model.predict_proba(X)[:, 1]
        loaded_pred = loaded.predict_proba(X)[:, 1]
        np.testing.assert_array_almost_equal(orig_pred, loaded_pred)


class TestXGModelEvaluation:
    """Tests for model evaluation."""

    def test_evaluate_returns_metrics(self):
        rng = np.random.default_rng(42)
        n = 100
        X = pd.DataFrame({"f1": rng.standard_normal(n), "f2": rng.standard_normal(n)})
        y_true = rng.choice([0, 1], size=n, p=[0.9, 0.1])

        model = xgb.XGBClassifier(
            n_estimators=10, max_depth=3, use_label_encoder=False, eval_metric="logloss"
        )
        model.fit(X, y_true)

        metrics = evaluate_xg_model(model, X, pd.Series(y_true))
        assert "log_loss" in metrics
        assert "roc_auc" in metrics
        assert "brier_score" in metrics
        assert 0 <= metrics["roc_auc"] <= 1
        assert metrics["brier_score"] >= 0


class TestSHAPExplanation:
    """Tests for SHAP explanation."""

    def test_get_explainer(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"f1": rng.standard_normal(50), "f2": rng.standard_normal(50)})
        y = rng.choice([0, 1], size=50, p=[0.9, 0.1])
        model = xgb.XGBClassifier(n_estimators=10, max_depth=3, eval_metric="logloss")
        model.fit(X, y)

        explainer = get_explainer(model)
        assert explainer is not None

    def test_explain_shot_returns_dict(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame({"f1": rng.standard_normal(50), "f2": rng.standard_normal(50)})
        y = rng.choice([0, 1], size=50, p=[0.9, 0.1])
        model = xgb.XGBClassifier(n_estimators=10, max_depth=3, eval_metric="logloss")
        model.fit(X, y)

        shot = X.iloc[0]
        result = explain_shot(model, shot, feature_names=["f1", "f2"], top_n=2)

        assert "xg" in result
        assert "base_value" in result
        assert "feature_contributions" in result
        assert 0 <= result["xg"] <= 1
