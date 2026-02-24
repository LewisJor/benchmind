"""Tests for feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmind.features.shot_features import (
    HIGH_DANGER_DISTANCE,
    MEDIUM_DANGER_DISTANCE,
    NET_X,
    NET_Y,
    engineer_shot_features,
)


class TestShotFeatures:
    """Tests for shot feature engineering."""

    def test_engineer_features_adds_location(self, sample_shots_df: pd.DataFrame):
        result = engineer_shot_features(sample_shots_df)
        assert "distance_to_net" in result.columns
        assert "angle_to_net" in result.columns
        assert "abs_angle" in result.columns

    def test_engineer_features_adds_slot(self, sample_shots_df: pd.DataFrame):
        result = engineer_shot_features(sample_shots_df)
        assert "in_slot" in result.columns
        assert "in_inner_slot" in result.columns
        assert "behind_net" in result.columns

    def test_engineer_features_adds_shot_type(self, sample_shots_df: pd.DataFrame):
        result = engineer_shot_features(sample_shots_df)
        shot_type_cols = [c for c in result.columns if c.startswith("shot_type_")]
        assert len(shot_type_cols) > 0

    def test_distance_calculation(self):
        df = pd.DataFrame(
            {
                "xCordAdjusted": [89.0, 89.0, 50.0],
                "yCordAdjusted": [0.0, 10.0, 0.0],
                "shotType": ["wrist"] * 3,
                "shotAngleAdjusted": [0.0, 10.0, 0.0],
                "arenaAdjustedShotDistance": [0.0, 10.0, 39.0],
                "lastEventCategory": ["shot"] * 3,
                "timeSinceLastEvent": [5.0] * 3,
                "distanceFromLastEvent": [10.0] * 3,
                "speedFromLastEvent": [5.0] * 3,
                "homeSkatersOnIce": [5] * 3,
                "awaySkatersOnIce": [5] * 3,
                "homeTeamGoals": [0] * 3,
                "awayTeamGoals": [0] * 3,
                "isHome": [1] * 3,
                "period": [1] * 3,
                "time": [300] * 3,
                "is_goal": [0] * 3,
            }
        )
        result = engineer_shot_features(df)
        # Shot from net position should have distance ~0
        assert result["distance_to_net"].iloc[0] < 1.0

    def test_no_nans_in_key_features(self, sample_shots_df: pd.DataFrame):
        result = engineer_shot_features(sample_shots_df)
        key_features = ["distance_to_net", "angle_to_net", "in_slot"]
        for col in key_features:
            assert not result[col].isna().any(), f"NaN found in {col}"

    def test_danger_zone_classification(self, sample_shots_df: pd.DataFrame):
        result = engineer_shot_features(sample_shots_df)
        if "danger_zone" in result.columns:
            valid_zones = {"high", "medium", "low"}
            assert set(result["danger_zone"].unique()).issubset(valid_zones)
