"""Shot-level feature engineering for the xG model.

Engineers ~100+ features from MoneyPuck shot data and NHL play-by-play,
organized into groups: location, shot type, pre-shot events, game state,
tracking (EDGE), historical, and arena adjustments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

# NHL rink dimensions (feet)
RINK_LENGTH = 200
RINK_WIDTH = 85
NET_X = 89.0  # Distance from center ice to goal line
NET_Y = 0.0  # Center of the net (y-axis)

# Shot danger zones (distance from net in feet)
HIGH_DANGER_DISTANCE = 25
MEDIUM_DANGER_DISTANCE = 45


def engineer_shot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer all shot-level features from raw MoneyPuck data.

    Args:
        df: Raw MoneyPuck shots DataFrame (or equivalent with standard columns).

    Returns:
        DataFrame with all engineered features appended.
    """
    logger.info(f"Engineering shot features for {len(df):,} shots")
    df = df.copy()

    # Location features
    df = _add_location_features(df)

    # Shot type features
    df = _add_shot_type_features(df)

    # Pre-shot event features
    df = _add_pre_shot_features(df)

    # Game state features
    df = _add_game_state_features(df)

    # Tracking / EDGE features
    df = _add_tracking_features(df)

    # Historical features
    df = _add_historical_features(df)

    # Arena adjustment features
    df = _add_arena_features(df)

    # Danger zone classification
    df = _add_danger_zone(df)

    feature_cols = get_feature_columns(df)
    logger.info(f"Engineered {len(feature_cols)} features")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get the list of feature column names (excludes target and metadata)."""
    metadata_cols = {
        "goal",
        "game_id",
        "season",
        "shooterPlayerId",
        "shooterName",
        "goaliePlayerId",
        "goalieName",
        "team",
        "isPlayoffGame",
        "event",
        "id",
        "source_file",
    }
    return [c for c in df.columns if c not in metadata_cols and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, np.bool_]]


# --- Location Features ---

def _add_location_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add shot location features."""
    # Use arena-adjusted coordinates if available, else raw
    x_col = "arenaAdjustedXCord" if "arenaAdjustedXCord" in df.columns else "xCord"
    y_col = "arenaAdjustedYCord" if "arenaAdjustedYCord" in df.columns else "yCord"

    if x_col not in df.columns or y_col not in df.columns:
        logger.warning("No coordinate columns found, skipping location features")
        return df

    x = df[x_col].astype(float)
    y = df[y_col].astype(float)

    # Distance to net
    df["distance_to_net"] = np.sqrt((NET_X - x.abs()) ** 2 + (NET_Y - y) ** 2)

    # Angle to net (from shooter's perspective)
    df["angle_to_net"] = np.degrees(np.arctan2(y.abs(), NET_X - x.abs()))

    # Absolute y-coordinate (distance from center line)
    df["abs_y"] = y.abs()

    # Is shot from the slot (high danger area in front of net)
    df["in_slot"] = ((df["distance_to_net"] < HIGH_DANGER_DISTANCE) & (df["abs_y"] < 15)).astype(
        int
    )

    # Is shot from the inner slot (royal road area)
    df["in_inner_slot"] = (
        (df["distance_to_net"] < 15) & (df["abs_y"] < 8)
    ).astype(int)

    # Shot side (left/right relative to shooter facing net)
    df["shot_side"] = np.where(y > 0, 1, np.where(y < 0, -1, 0))

    # Quadrant (divides offensive zone into 4 quadrants)
    df["x_from_goal"] = NET_X - x.abs()
    df["is_behind_net"] = (x.abs() > NET_X).astype(int)

    # Distance squared (non-linear relationship with goal probability)
    df["distance_squared"] = df["distance_to_net"] ** 2

    # Angle squared
    df["angle_squared"] = df["angle_to_net"] ** 2

    # Distance * angle interaction
    df["distance_angle_interaction"] = df["distance_to_net"] * df["angle_to_net"]

    return df


# --- Shot Type Features ---

def _add_shot_type_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add shot type one-hot encodings and related features."""
    if "shotType" not in df.columns:
        return df

    shot_types = ["wrist", "slap", "snap", "backhand", "tip", "wrap", "deflection"]
    for st in shot_types:
        df[f"shot_type_{st}"] = (df["shotType"] == st).astype(int)

    return df


# --- Pre-Shot Event Features ---

def _add_pre_shot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features about events preceding the shot."""
    # Rebound: shot within 3 seconds of prior shot
    if "shotRebound" in df.columns:
        df["is_rebound"] = df["shotRebound"].fillna(0).astype(int)
    elif "lastEventCategory" in df.columns:
        df["is_rebound"] = (df["lastEventCategory"] == "shot").astype(int)
    else:
        df["is_rebound"] = 0

    # Rush: zone entry within 4 seconds before shot
    if "shotRush" in df.columns:
        df["is_rush"] = df["shotRush"].fillna(0).astype(int)
    else:
        df["is_rush"] = 0

    # Time since last event
    if "timeSinceLastEvent" in df.columns:
        df["time_since_last_event"] = df["timeSinceLastEvent"].fillna(0).astype(float)
    else:
        df["time_since_last_event"] = 0.0

    # Distance from last event
    if "distanceFromLastEvent" in df.columns:
        df["distance_from_last_event"] = df["distanceFromLastEvent"].fillna(0).astype(float)
    else:
        df["distance_from_last_event"] = 0.0

    # Last event type categories
    if "lastEventCategory" in df.columns:
        last_events = ["shot", "faceoff", "giveaway", "takeaway", "hit"]
        for evt in last_events:
            df[f"last_event_{evt}"] = (df["lastEventCategory"] == evt).astype(int)

    # Cross-ice pass (lateral movement > 20 feet before shot)
    if "lastEventxCord_adjusted" in df.columns and "lastEventyCord_adjusted" in df.columns:
        y_col = "arenaAdjustedYCord" if "arenaAdjustedYCord" in df.columns else "yCord"
        if y_col in df.columns:
            lateral_dist = (df[y_col] - df["lastEventyCord_adjusted"]).abs()
            df["cross_ice_pass"] = (lateral_dist > 20).astype(int)
        else:
            df["cross_ice_pass"] = 0
    else:
        df["cross_ice_pass"] = 0

    return df


# --- Game State Features ---

def _add_game_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add game state context features."""
    # Score differential
    if "homeTeamGoals" in df.columns and "awayTeamGoals" in df.columns:
        df["score_diff"] = df["homeTeamGoals"] - df["awayTeamGoals"]
        df["abs_score_diff"] = df["score_diff"].abs()
        df["is_trailing"] = (df["score_diff"] < 0).astype(int)
        df["is_tied"] = (df["score_diff"] == 0).astype(int)
        df["is_leading"] = (df["score_diff"] > 0).astype(int)

    # Strength state
    if "homeSkatersOnIce" in df.columns and "awaySkatersOnIce" in df.columns:
        home = df["homeSkatersOnIce"].fillna(5).astype(int)
        away = df["awaySkatersOnIce"].fillna(5).astype(int)
        df["is_5v5"] = ((home == 5) & (away == 5)).astype(int)
        df["is_power_play"] = (home > away).astype(int)
        df["is_shorthanded"] = (home < away).astype(int)
        df["skater_advantage"] = home - away
        df["is_empty_net"] = ((home < 5) | (away < 5)).astype(int)

    # Period
    if "period" in df.columns:
        df["is_overtime"] = (df["period"] > 3).astype(int)
        for p in [1, 2, 3]:
            df[f"period_{p}"] = (df["period"] == p).astype(int)

    # Time in period
    if "time" in df.columns:
        df["seconds_remaining_period"] = df["time"].astype(float)
        df["is_last_5_minutes"] = (df["seconds_remaining_period"] < 300).astype(int)
        df["is_last_2_minutes"] = (df["seconds_remaining_period"] < 120).astype(int)

    return df


# --- Tracking / EDGE Features ---

def _add_tracking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add EDGE tracking features (when available)."""
    # These columns may not exist in all datasets
    tracking_cols = {
        "speedFromLastEvent": "shooter_speed",
        "shooterSpeed": "shooter_speed_mph",
        "shotSpeed": "shot_speed_mph",
        "distanceSkated": "distance_skated_10s",
    }
    for src, dst in tracking_cols.items():
        if src in df.columns:
            df[dst] = df[src].fillna(0).astype(float)

    # Derived: speed at shot (if available)
    if "shooter_speed_mph" in df.columns:
        df["shooter_speed_high"] = (df["shooter_speed_mph"] > 18).astype(int)

    return df


# --- Historical Features ---

def _add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add historical player/goalie features.

    These are typically joined from pre-computed player stats tables.
    Placeholder columns are created here and should be populated
    from the feature store or pre-computed aggregates.
    """
    historical_cols = [
        "shooter_career_sh_pct",
        "shooter_season_xg_per_60",
        "shooter_season_goals",
        "goalie_season_sv_pct",
        "goalie_sv_pct_by_shot_type",
    ]
    for col in historical_cols:
        if col not in df.columns:
            df[col] = 0.0

    return df


# --- Arena Adjustment Features ---

def _add_arena_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add arena-specific adjustment features."""
    if "isHomeTeam" in df.columns:
        df["is_home"] = df["isHomeTeam"].fillna(0).astype(int)
    elif "homeTeamCode" in df.columns and "team" in df.columns:
        df["is_home"] = (df["team"] == df["homeTeamCode"]).astype(int)
    else:
        df["is_home"] = 0

    # Arena shot recording bias (placeholder — requires per-arena calibration)
    if "arenaAdjustedXCord" in df.columns and "xCord" in df.columns:
        df["arena_x_adjustment"] = (
            df["arenaAdjustedXCord"].fillna(0) - df["xCord"].fillna(0)
        ).abs()
    else:
        df["arena_x_adjustment"] = 0.0

    return df


# --- Danger Zone ---

def _add_danger_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Classify shots into danger zones."""
    if "distance_to_net" not in df.columns:
        return df

    conditions = [
        df["distance_to_net"] <= HIGH_DANGER_DISTANCE,
        df["distance_to_net"] <= MEDIUM_DANGER_DISTANCE,
    ]
    choices = [2, 1]  # 2=high danger, 1=medium, 0=low
    df["danger_zone"] = np.select(conditions, choices, default=0)
    df["is_high_danger"] = (df["danger_zone"] == 2).astype(int)
    df["is_medium_danger"] = (df["danger_zone"] == 1).astype(int)
    df["is_low_danger"] = (df["danger_zone"] == 0).astype(int)

    return df
