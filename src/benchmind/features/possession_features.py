"""Possession chain construction from play-by-play data.

Builds possession sequences by grouping consecutive events by the same team,
broken by stoppages, turnovers, or zone exits. Each possession chain is a
sequence of events that can be used for Action2Vec training and tactical analysis.
"""

from __future__ import annotations

import pandas as pd
from loguru import logger

# Events that end a possession
STOPPAGE_EVENTS = {"stoppage", "period-end", "game-end", "penalty"}
TURNOVER_EVENTS = {"giveaway", "lost-faceoff"}

# Token format for Action2Vec: "{event_type}_{zone}_{strength}_{outcome}"
ZONE_MAP = {"O": "oz", "N": "nz", "D": "dz"}


def build_possession_chains(
    pbp_df: pd.DataFrame,
    max_gap_seconds: float = 10.0,
) -> pd.DataFrame:
    """Build possession chains from play-by-play DataFrame.

    A possession chain is a sequence of consecutive events by the same team.
    Chains are broken by:
    - Change of possession (event by different team)
    - Stoppage events
    - Time gap > max_gap_seconds between events

    Args:
        pbp_df: Play-by-play DataFrame with columns:
            game_id, event_type, event_owner_team_id, time_in_period_seconds,
            period, x_coord, y_coord, zone_code
        max_gap_seconds: Maximum time between events to be considered same possession.

    Returns:
        DataFrame with one row per event, augmented with possession chain info.
    """
    if pbp_df.empty:
        return pbp_df

    df = pbp_df.sort_values(["game_id", "period", "time_in_period_seconds"]).copy()
    logger.info(f"Building possession chains from {len(df):,} play-by-play events")

    # Identify possession breaks
    df["prev_team"] = df.groupby("game_id")["event_owner_team_id"].shift(1)
    df["prev_time"] = df.groupby("game_id")["time_in_period_seconds"].shift(1)
    df["prev_period"] = df.groupby("game_id")["period"].shift(1)

    # A new possession starts when:
    df["new_possession"] = (
        # Team changes
        (df["event_owner_team_id"] != df["prev_team"])
        # Period changes
        | (df["period"] != df["prev_period"])
        # Time gap too large
        | ((df["time_in_period_seconds"] - df["prev_time"]).abs() > max_gap_seconds)
        # Stoppage event
        | (df["event_type"].str.lower().isin(STOPPAGE_EVENTS))
        # First event
        | (df["prev_team"].isna())
    )

    # Assign possession IDs
    df["possession_id"] = df.groupby("game_id")["new_possession"].cumsum()

    # Compute possession-level features
    df = _add_possession_features(df)

    # Clean up temp columns
    df = df.drop(columns=["prev_team", "prev_time", "prev_period", "new_possession"])

    n_possessions = df.groupby(["game_id", "possession_id"]).ngroups
    logger.info(f"Built {n_possessions:,} possession chains")

    return df


def _add_possession_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features computed at the possession level."""
    group = df.groupby(["game_id", "possession_id"])

    # Event count in possession
    df["possession_event_count"] = group["event_type"].transform("count")

    # Duration of possession (seconds)
    df["possession_duration"] = group["time_in_period_seconds"].transform(
        lambda x: x.max() - x.min()
    )

    # Event order within possession
    df["event_order_in_possession"] = group.cumcount()

    # Zone progression: did possession start in DZ and reach OZ?
    df["possession_start_zone"] = group["zone_code"].transform("first")

    # Shot in possession?
    df["possession_has_shot"] = group["event_type"].transform(
        lambda x: x.str.lower().isin(["shot-on-goal", "goal", "missed-shot"]).any()
    ).astype(int)

    # Goal in possession?
    df["possession_has_goal"] = group["event_type"].transform(
        lambda x: (x.str.lower() == "goal").any()
    ).astype(int)

    return df


def tokenize_possession(
    possession_df: pd.DataFrame,
    event_col: str = "event_type",
    zone_col: str = "zone_code",
    strength_col: str = "strength_state",
) -> list[str]:
    """Convert a possession chain into Action2Vec tokens.

    Token format: "{event_type}_{zone}_{strength}_{outcome}"

    Args:
        possession_df: DataFrame rows for a single possession chain.
        event_col: Column name for event type.
        zone_col: Column name for zone code.
        strength_col: Column name for strength state.

    Returns:
        List of token strings.
    """
    tokens = []
    for _, row in possession_df.iterrows():
        event = str(row.get(event_col, "unknown")).lower().replace(" ", "-")
        zone = ZONE_MAP.get(str(row.get(zone_col, "")), "unk")

        strength = str(row.get(strength_col, "5v5"))

        # Determine outcome
        event_lower = event.lower()
        if "goal" in event_lower:
            outcome = "goal"
        elif event_lower in ("shot-on-goal",):
            outcome = "save"
        elif "miss" in event_lower:
            outcome = "miss"
        elif "complete" in event_lower or event_lower == "play":
            outcome = "success"
        elif "incomplete" in event_lower or event_lower in TURNOVER_EVENTS:
            outcome = "fail"
        else:
            outcome = "neutral"

        token = f"{event}_{zone}_{strength}_{outcome}"
        tokens.append(token)

    return tokens


def build_game_sequences(
    pbp_df: pd.DataFrame, max_gap_seconds: float = 10.0
) -> list[list[str]]:
    """Build Action2Vec training sequences from a game's play-by-play.

    Returns a list of token sequences, one per possession chain.
    """
    chains_df = build_possession_chains(pbp_df, max_gap_seconds=max_gap_seconds)

    sequences = []
    for (game_id, poss_id), group in chains_df.groupby(["game_id", "possession_id"]):
        tokens = tokenize_possession(group)
        if len(tokens) >= 2:  # Skip single-event possessions
            sequences.append(tokens)

    logger.info(f"Built {len(sequences)} token sequences for Action2Vec")
    return sequences
