"""Game context features.

Features that capture the broader game context: score effects, venue,
schedule context (back-to-back), and time-based features.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from loguru import logger


def add_context_features(
    shots_df: pd.DataFrame,
    schedule_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add game context features to the shots DataFrame.

    Args:
        shots_df: Shots DataFrame with game_id, period, time columns.
        schedule_df: Optional schedule DataFrame for back-to-back detection.

    Returns:
        DataFrame with context features added.
    """
    df = shots_df.copy()
    logger.info(f"Adding context features to {len(df):,} shots")

    df = _add_score_effects(df)
    df = _add_time_features(df)
    df = _add_momentum_features(df)

    if schedule_df is not None:
        df = _add_schedule_features(df, schedule_df)

    return df


def _add_score_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Add score-state features that capture score effects on play style.

    Hockey teams play differently based on score:
    - Trailing teams take more risks → higher shot volumes
    - Leading teams sit back → more defensive
    - Close games → tighter checking
    """
    if "score_diff" not in df.columns:
        if "homeTeamGoals" in df.columns and "awayTeamGoals" in df.columns:
            df["score_diff"] = df["homeTeamGoals"] - df["awayTeamGoals"]
        else:
            return df

    # Score state categories
    df["score_state_close"] = (df["score_diff"].abs() <= 1).astype(int)
    df["score_state_blowout"] = (df["score_diff"].abs() >= 3).astype(int)

    # Trailing by 1, 2, 3+
    df["trailing_by_1"] = (df["score_diff"] == -1).astype(int)
    df["trailing_by_2"] = (df["score_diff"] == -2).astype(int)
    df["trailing_by_3plus"] = (df["score_diff"] <= -3).astype(int)

    # Leading equivalents
    df["leading_by_1"] = (df["score_diff"] == 1).astype(int)
    df["leading_by_2"] = (df["score_diff"] == 2).astype(int)
    df["leading_by_3plus"] = (df["score_diff"] >= 3).astype(int)

    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features."""
    if "period" not in df.columns:
        return df

    # Total game seconds elapsed (approximate)
    if "time_in_period_seconds" in df.columns:
        period_offset = (df["period"].clip(upper=3) - 1) * 1200  # 20 min periods
        df["total_game_seconds"] = period_offset + df["time_in_period_seconds"]

        # Normalized game time (0 to 1)
        df["game_time_normalized"] = df["total_game_seconds"] / 3600.0  # 60 min regulation

        # Time remaining in regulation
        df["regulation_seconds_remaining"] = (3600 - df["total_game_seconds"]).clip(lower=0)

    # Late game situations
    if "regulation_seconds_remaining" in df.columns and "score_diff" in df.columns:
        # Trailing in final 5 minutes (desperate situation)
        df["trailing_late"] = (
            (df["regulation_seconds_remaining"] < 300) & (df["score_diff"] < 0)
        ).astype(int)

        # Leading in final 5 minutes (protect lead)
        df["leading_late"] = (
            (df["regulation_seconds_remaining"] < 300) & (df["score_diff"] > 0)
        ).astype(int)

        # Tied in final 5 minutes (cautious play)
        df["tied_late"] = (
            (df["regulation_seconds_remaining"] < 300) & (df["score_diff"] == 0)
        ).astype(int)

    return df


def _add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add momentum-based features within a game.

    Captures recent shot volume as a proxy for territorial dominance.
    """
    if "game_id" not in df.columns:
        return df

    # Sort by game and time
    sort_cols = ["game_id"]
    if "total_game_seconds" in df.columns:
        sort_cols.append("total_game_seconds")
    elif "sort_order" in df.columns:
        sort_cols.append("sort_order")
    df = df.sort_values(sort_cols)

    # Rolling shot count (last 5 events by same team)
    if "event_owner_team_id" in df.columns:
        # Count of recent events by the shooting team
        df["team_recent_shots"] = (
            df.groupby(["game_id", "event_owner_team_id"]).cumcount()
        )

    return df


def _add_schedule_features(
    df: pd.DataFrame, schedule_df: pd.DataFrame
) -> pd.DataFrame:
    """Add schedule context features (back-to-back, rest days).

    Args:
        df: Shots DataFrame with game_id.
        schedule_df: Schedule with game_id, date, home_team, away_team.
    """
    if schedule_df.empty or "game_id" not in schedule_df.columns:
        return df

    sched = schedule_df.sort_values("date").copy()

    # Compute days since last game for each team
    rest_days = {}
    for team_col in ["home_team", "away_team"]:
        if team_col not in sched.columns:
            continue
        for team in sched[team_col].unique():
            team_games = sched[sched[team_col] == team].sort_values("date")
            team_games["prev_date"] = team_games["date"].shift(1)
            team_games["rest_days"] = (
                pd.to_datetime(team_games["date"]) - pd.to_datetime(team_games["prev_date"])
            ).dt.days
            for _, row in team_games.iterrows():
                rest_days[(row["game_id"], team)] = row.get("rest_days", 3)

    # Map rest days to shots
    if rest_days:
        df["team_rest_days"] = df.apply(
            lambda r: rest_days.get((r.get("game_id"), r.get("team")), 3), axis=1
        )
        df["is_back_to_back"] = (df["team_rest_days"] == 1).astype(int)
        df["is_well_rested"] = (df["team_rest_days"] >= 3).astype(int)

    return df
