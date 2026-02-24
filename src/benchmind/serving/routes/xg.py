"""xG model endpoints: predict, game shots, explain."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from loguru import logger

from benchmind.serving.schemas import (
    FeatureContribution,
    GameXGResponse,
    XGExplanation,
    XGPrediction,
    XGPredictRequest,
    XGPredictResponse,
)

router = APIRouter(prefix="/xg", tags=["xg"])

# In-memory model cache (set during app lifespan)
_model = None
_feature_names: list[str] = []


def set_model(model: Any, feature_names: list[str]) -> None:
    """Set the xG model for serving (called during app startup)."""
    global _model, _feature_names
    _model = model
    _feature_names = feature_names


@router.post("/predict", response_model=XGPredictResponse)
async def predict_xg(request: XGPredictRequest) -> XGPredictResponse:
    """Predict xG for a single shot."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    shot = request.shot
    features = _build_features(shot)

    try:
        xg_value = float(_model.predict_proba(features)[:, 1][0])
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    prediction = XGPrediction(xg=xg_value)

    # Generate explanation
    try:
        from benchmind.models.xg.explain import explain_shot

        explanation_data = explain_shot(_model, features, _feature_names, top_n=10)
        explanation = XGExplanation(
            xg=explanation_data["xg"],
            base_value=explanation_data["base_value"],
            feature_contributions=[
                FeatureContribution(
                    feature=c["feature"],
                    shap_value=c["shap_value"],
                    feature_value=c["feature_value"],
                )
                for c in explanation_data["feature_contributions"]
            ],
        )
    except Exception as e:
        logger.warning(f"SHAP explanation failed: {e}")
        explanation = None

    return XGPredictResponse(prediction=prediction, explanation=explanation)


@router.post("/game/{game_id}", response_model=GameXGResponse)
async def game_xg(game_id: int) -> GameXGResponse:
    """Get xG predictions for all shots in a game."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        from benchmind.ingestion.nhl_api import NHLApiClient

        async with NHLApiClient() as client:
            pbp_df = await client.get_play_by_play_df(game_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Game {game_id} not found: {e}")

    if pbp_df.empty:
        raise HTTPException(status_code=404, detail=f"No play-by-play data for game {game_id}")

    # Filter to shot events
    shot_events = {"shot-on-goal", "goal", "missed-shot"}
    shots_df = pbp_df[pbp_df["event_type"].str.lower().isin(shot_events)].copy()

    if shots_df.empty:
        return GameXGResponse(
            game_id=game_id, total_shots=0, home_xg=0.0, away_xg=0.0
        )

    # Engineer features and predict
    from benchmind.features.shot_features import engineer_shot_features

    shots_df = engineer_shot_features(shots_df)

    feature_cols = [c for c in _feature_names if c in shots_df.columns]
    X = shots_df[feature_cols].fillna(0)

    try:
        shots_df["xg"] = _model.predict_proba(X)[:, 1]
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Aggregate by team
    home_xg = float(shots_df[shots_df.get("is_home", 0) == 1]["xg"].sum())
    away_xg = float(shots_df[shots_df.get("is_home", 0) == 0]["xg"].sum())

    shot_list = shots_df[
        ["event_type", "x_coord", "y_coord", "xg", "period"]
    ].to_dict(orient="records")

    return GameXGResponse(
        game_id=game_id,
        total_shots=len(shots_df),
        home_xg=home_xg,
        away_xg=away_xg,
        shots=shot_list,
    )


@router.get("/explain/{shot_id}")
async def explain_shot_endpoint(shot_id: str) -> dict[str, Any]:
    """Get SHAP explanation for a specific shot."""
    # In production, this would look up the shot by ID from the database
    raise HTTPException(
        status_code=501,
        detail="Shot lookup by ID requires database. Use POST /xg/predict instead.",
    )


def _build_features(shot: Any) -> pd.DataFrame:
    """Build a feature DataFrame from a ShotFeatures request."""
    import numpy as np

    from benchmind.features.shot_features import NET_X, NET_Y

    data: dict[str, Any] = {}

    # Location features
    x, y = abs(shot.x_coord), shot.y_coord
    data["distance_to_net"] = np.sqrt((NET_X - x) ** 2 + (NET_Y - y) ** 2)
    data["angle_to_net"] = np.degrees(np.arctan2(abs(y), NET_X - x))
    data["abs_y"] = abs(y)
    data["in_slot"] = int(data["distance_to_net"] < 25 and abs(y) < 15)
    data["in_inner_slot"] = int(data["distance_to_net"] < 15 and abs(y) < 8)
    data["is_behind_net"] = int(x > NET_X)
    data["distance_squared"] = data["distance_to_net"] ** 2
    data["angle_squared"] = data["angle_to_net"] ** 2
    data["distance_angle_interaction"] = data["distance_to_net"] * data["angle_to_net"]

    # Shot type
    shot_types = ["wrist", "slap", "snap", "backhand", "tip", "wrap", "deflection"]
    for st in shot_types:
        data[f"shot_type_{st}"] = int(shot.shot_type == st)

    # Pre-shot
    data["is_rebound"] = int(shot.is_rebound)
    data["is_rush"] = int(shot.is_rush)
    data["cross_ice_pass"] = int(shot.cross_ice_pass)
    data["time_since_last_event"] = 0.0
    data["distance_from_last_event"] = 0.0

    # Game state
    data["score_diff"] = shot.score_diff
    data["is_5v5"] = int(shot.strength_state == "5v5")
    data["is_power_play"] = int("5v4" in shot.strength_state or "5v3" in shot.strength_state)
    data["is_shorthanded"] = int("4v5" in shot.strength_state or "3v5" in shot.strength_state)
    data["skater_advantage"] = 0
    data["is_overtime"] = int(shot.period > 3)
    for p in [1, 2, 3]:
        data[f"period_{p}"] = int(shot.period == p)

    # Context
    data["is_home"] = int(shot.is_home)
    data["danger_zone"] = 2 if data["distance_to_net"] < 25 else (1 if data["distance_to_net"] < 45 else 0)
    data["is_high_danger"] = int(data["danger_zone"] == 2)
    data["is_medium_danger"] = int(data["danger_zone"] == 1)
    data["is_low_danger"] = int(data["danger_zone"] == 0)

    # Tracking
    data["shooter_speed_mph"] = shot.shooter_speed_mph or 0.0

    # Historical placeholders
    data["shooter_career_sh_pct"] = 0.0
    data["goalie_season_sv_pct"] = 0.0

    df = pd.DataFrame([data])
    # Ensure all expected features exist
    for col in _feature_names:
        if col not in df.columns:
            df[col] = 0.0

    return df[_feature_names] if _feature_names else df
