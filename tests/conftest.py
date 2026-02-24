"""Shared test fixtures for BenchMind test suite."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_shots_df() -> pd.DataFrame:
    """Create a sample shots DataFrame mimicking MoneyPuck data."""
    rng = np.random.default_rng(42)
    n = 200

    return pd.DataFrame(
        {
            "shotID": range(n),
            "season": [20232024] * n,
            "game_id": rng.integers(2023020001, 2023021300, size=n),
            "period": rng.integers(1, 4, size=n),
            "time": rng.integers(0, 1200, size=n),
            "team": rng.choice(["TOR", "MTL", "BOS", "NYR"], size=n),
            "shooterName": rng.choice(
                ["Player A", "Player B", "Player C", "Player D"], size=n
            ),
            "shooterPlayerId": rng.integers(8470000, 8490000, size=n),
            "isHome": rng.choice([0, 1], size=n),
            "xCordAdjusted": rng.uniform(25, 89, size=n),
            "yCordAdjusted": rng.uniform(-42, 42, size=n),
            "shotType": rng.choice(
                ["wrist", "slap", "snap", "backhand", "tip", "deflection"], size=n
            ),
            "shotAngleAdjusted": rng.uniform(-60, 60, size=n),
            "arenaAdjustedShotDistance": rng.uniform(5, 80, size=n),
            "lastEventCategory": rng.choice(
                ["faceoff", "shot", "pass", "takeaway", "zone_entry"], size=n
            ),
            "timeSinceLastEvent": rng.uniform(0, 30, size=n),
            "distanceFromLastEvent": rng.uniform(0, 100, size=n),
            "speedFromLastEvent": rng.uniform(0, 30, size=n),
            "homeSkatersOnIce": rng.choice([3, 4, 5, 6], size=n),
            "awaySkatersOnIce": rng.choice([3, 4, 5, 6], size=n),
            "homeTeamGoals": rng.integers(0, 5, size=n),
            "awayTeamGoals": rng.integers(0, 5, size=n),
            "is_goal": rng.choice([0, 1], size=n, p=[0.92, 0.08]),
        }
    )


@pytest.fixture
def sample_feature_names() -> list[str]:
    """List of feature names used by the xG model."""
    return [
        "distance_to_net",
        "angle_to_net",
        "abs_angle",
        "in_slot",
        "in_inner_slot",
        "behind_net",
        "shot_type_wrist",
        "shot_type_slap",
        "shot_type_snap",
        "shot_type_backhand",
        "is_rebound",
        "is_rush",
        "cross_ice_pass",
        "time_since_last_event",
        "score_diff",
        "is_power_play",
        "period",
        "game_seconds",
    ]


@pytest.fixture
def mock_xgb_model():
    """Create a mock XGBoost model."""
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.92, 0.08]])
    model.feature_names_in_ = [
        "distance_to_net",
        "angle_to_net",
        "abs_angle",
        "in_slot",
    ]
    return model


@pytest.fixture
def sample_shap_explanation() -> dict:
    """Sample SHAP explanation output."""
    return {
        "xg": 0.15,
        "base_value": 0.08,
        "feature_contributions": [
            {
                "feature": "distance_to_net",
                "shap_value": 0.05,
                "feature_value": 15.0,
                "display_name": "Shot Distance",
            },
            {
                "feature": "angle_to_net",
                "shap_value": 0.03,
                "feature_value": 25.0,
                "display_name": "Shot Angle",
            },
            {
                "feature": "is_rebound",
                "shap_value": -0.02,
                "feature_value": 0.0,
                "display_name": "Rebound",
            },
        ],
    }


@pytest.fixture
def tmp_model_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for model artifacts."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Create a temporary directory for data."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "raw").mkdir()
    (data_dir / "processed").mkdir()
    return data_dir
