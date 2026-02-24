"""Player-level feature aggregation.

Computes season and game-level player metrics for use in the xG model
(historical features) and for player scouting/comparison.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger


def compute_player_season_stats(
    shots_df: pd.DataFrame,
    season: str | None = None,
) -> pd.DataFrame:
    """Compute season-level player statistics from shot data.

    Args:
        shots_df: MoneyPuck-format shots DataFrame.
        season: Optional season filter.

    Returns:
        DataFrame with one row per player-season with aggregated metrics.
    """
    df = shots_df.copy()
    if season is not None:
        df = df[df["season"] == season]

    if df.empty:
        return pd.DataFrame()

    player_col = "shooterPlayerId" if "shooterPlayerId" in df.columns else "shooting_player_id"
    name_col = "shooterName" if "shooterName" in df.columns else None

    if player_col not in df.columns:
        logger.warning(f"No player ID column found ({player_col})")
        return pd.DataFrame()

    agg_dict: dict[str, tuple[str, str]] = {
        "total_shots": ("goal", "count"),
        "total_goals": ("goal", "sum"),
    }

    # Add conditional aggregations based on available columns
    if "distance_to_net" in df.columns:
        agg_dict["avg_shot_distance"] = ("distance_to_net", "mean")
    if "angle_to_net" in df.columns:
        agg_dict["avg_shot_angle"] = ("angle_to_net", "mean")
    if "is_high_danger" in df.columns:
        agg_dict["high_danger_shots"] = ("is_high_danger", "sum")
    if "is_rebound" in df.columns:
        agg_dict["rebound_shots"] = ("is_rebound", "sum")
    if "is_rush" in df.columns:
        agg_dict["rush_shots"] = ("is_rush", "sum")
    if "cross_ice_pass" in df.columns:
        agg_dict["cross_ice_shots"] = ("cross_ice_pass", "sum")

    group_cols = [player_col]
    if "season" in df.columns:
        group_cols.append("season")

    stats = df.groupby(group_cols).agg(**agg_dict).reset_index()

    # Derived metrics
    stats["shooting_pct"] = (stats["total_goals"] / stats["total_shots"].clip(lower=1)) * 100

    if "high_danger_shots" in stats.columns:
        stats["high_danger_pct"] = (
            stats["high_danger_shots"] / stats["total_shots"].clip(lower=1)
        ) * 100

    # Add player name if available
    if name_col and name_col in df.columns:
        name_map = df.drop_duplicates(subset=[player_col])[[player_col, name_col]]
        stats = stats.merge(name_map, on=player_col, how="left")

    stats = stats.rename(columns={player_col: "player_id"})
    logger.info(f"Computed season stats for {len(stats)} players")
    return stats


def compute_goalie_season_stats(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Compute goalie season statistics from shot data.

    Args:
        shots_df: MoneyPuck-format shots DataFrame.

    Returns:
        DataFrame with one row per goalie-season.
    """
    df = shots_df.copy()

    goalie_col = "goaliePlayerId" if "goaliePlayerId" in df.columns else "goalie_in_net_id"
    name_col = "goalieName" if "goalieName" in df.columns else None

    if goalie_col not in df.columns:
        logger.warning(f"No goalie ID column found ({goalie_col})")
        return pd.DataFrame()

    # Filter to shots with a goalie present
    df = df[df[goalie_col].notna()]

    group_cols = [goalie_col]
    if "season" in df.columns:
        group_cols.append("season")

    stats = (
        df.groupby(group_cols)
        .agg(
            shots_faced=("goal", "count"),
            goals_against=("goal", "sum"),
        )
        .reset_index()
    )

    stats["save_pct"] = 1 - (stats["goals_against"] / stats["shots_faced"].clip(lower=1))
    stats["saves"] = stats["shots_faced"] - stats["goals_against"]

    # Save percentage by shot type
    if "shotType" in df.columns:
        sv_pct_by_type = (
            df.groupby([goalie_col, "shotType"])
            .agg(shots=("goal", "count"), goals=("goal", "sum"))
            .reset_index()
        )
        sv_pct_by_type["sv_pct"] = 1 - (sv_pct_by_type["goals"] / sv_pct_by_type["shots"].clip(lower=1))
        # Pivot to wide format
        sv_pct_pivot = sv_pct_by_type.pivot_table(
            index=goalie_col, columns="shotType", values="sv_pct", fill_value=0
        )
        sv_pct_pivot.columns = [f"sv_pct_{col}" for col in sv_pct_pivot.columns]
        stats = stats.merge(sv_pct_pivot, on=goalie_col, how="left")

    # Save percentage by danger zone
    if "danger_zone" in df.columns:
        sv_pct_by_danger = (
            df.groupby([goalie_col, "danger_zone"])
            .agg(shots=("goal", "count"), goals=("goal", "sum"))
            .reset_index()
        )
        sv_pct_by_danger["sv_pct"] = 1 - (
            sv_pct_by_danger["goals"] / sv_pct_by_danger["shots"].clip(lower=1)
        )
        danger_names = {0: "low", 1: "medium", 2: "high"}
        sv_pct_by_danger["zone_name"] = sv_pct_by_danger["danger_zone"].map(danger_names)
        sv_pivot = sv_pct_by_danger.pivot_table(
            index=goalie_col, columns="zone_name", values="sv_pct", fill_value=0
        )
        sv_pivot.columns = [f"sv_pct_{col}_danger" for col in sv_pivot.columns]
        stats = stats.merge(sv_pivot, on=goalie_col, how="left")

    if name_col and name_col in df.columns:
        name_map = df.drop_duplicates(subset=[goalie_col])[[goalie_col, name_col]]
        stats = stats.merge(name_map, on=goalie_col, how="left")

    stats = stats.rename(columns={goalie_col: "goalie_id"})
    logger.info(f"Computed goalie stats for {len(stats)} goalies")
    return stats


def compute_player_game_stats(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-game player statistics."""
    df = shots_df.copy()
    player_col = "shooterPlayerId" if "shooterPlayerId" in df.columns else "shooting_player_id"

    if player_col not in df.columns or "game_id" not in df.columns:
        return pd.DataFrame()

    stats = (
        df.groupby([player_col, "game_id"])
        .agg(
            shots=("goal", "count"),
            goals=("goal", "sum"),
        )
        .reset_index()
        .rename(columns={player_col: "player_id"})
    )

    stats["shooting_pct"] = (stats["goals"] / stats["shots"].clip(lower=1)) * 100
    return stats


def join_historical_features(
    shots_df: pd.DataFrame,
    player_stats: pd.DataFrame,
    goalie_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Join pre-computed historical features onto the shots DataFrame.

    Used to populate historical feature columns for the xG model.
    """
    df = shots_df.copy()
    player_col = "shooterPlayerId" if "shooterPlayerId" in df.columns else "shooting_player_id"
    goalie_col = "goaliePlayerId" if "goaliePlayerId" in df.columns else "goalie_in_net_id"

    # Join shooter stats
    if not player_stats.empty and player_col in df.columns:
        shooter_cols = ["player_id", "shooting_pct", "total_shots"]
        available_cols = [c for c in shooter_cols if c in player_stats.columns]
        if available_cols:
            rename_map = {c: f"shooter_{c}" if c != "player_id" else c for c in available_cols}
            player_subset = player_stats[available_cols].rename(columns=rename_map)
            df = df.merge(
                player_subset,
                left_on=player_col,
                right_on="player_id",
                how="left",
                suffixes=("", "_hist"),
            )
            df["shooter_career_sh_pct"] = df.get("shooter_shooting_pct", 0.0).fillna(0.0)

    # Join goalie stats
    if not goalie_stats.empty and goalie_col in df.columns:
        goalie_cols = ["goalie_id", "save_pct"]
        available_cols = [c for c in goalie_cols if c in goalie_stats.columns]
        if available_cols:
            goalie_subset = goalie_stats[available_cols]
            df = df.merge(
                goalie_subset,
                left_on=goalie_col,
                right_on="goalie_id",
                how="left",
                suffixes=("", "_goalie_hist"),
            )
            df["goalie_season_sv_pct"] = df.get("save_pct", 0.0).fillna(0.0)

    return df
