"""Feast feature store definitions for BenchMind.

Defines entities and feature views that map to the engineered features.
These are used by the Feast feature store for both offline (training)
and online (serving) feature retrieval.
"""

from __future__ import annotations

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Bool, Float32, Float64, Int32, Int64, String

from benchmind.config import get_settings

settings = get_settings()

# --- Entities ---

shot_entity = Entity(
    name="shot_id",
    description="Unique identifier for a shot event",
)

player_entity = Entity(
    name="player_id",
    description="NHL player ID",
)

goalie_entity = Entity(
    name="goalie_id",
    description="NHL goalie ID",
)

game_entity = Entity(
    name="game_id",
    description="NHL game ID",
)

# --- Data Sources ---

shots_source = FileSource(
    path=str(settings.processed_data_dir / "shots_features.parquet"),
    timestamp_field="event_timestamp",
)

player_stats_source = FileSource(
    path=str(settings.processed_data_dir / "player_seasons.parquet"),
    timestamp_field="event_timestamp",
)

# --- Feature Views ---

shot_features_view = FeatureView(
    name="shot_features",
    entities=[shot_entity],
    ttl=timedelta(days=1),
    schema=[
        # Location
        Field(name="distance_to_net", dtype=Float32),
        Field(name="angle_to_net", dtype=Float32),
        Field(name="abs_y", dtype=Float32),
        Field(name="in_slot", dtype=Int32),
        Field(name="in_inner_slot", dtype=Int32),
        Field(name="is_behind_net", dtype=Int32),
        Field(name="distance_squared", dtype=Float32),
        Field(name="angle_squared", dtype=Float32),
        Field(name="distance_angle_interaction", dtype=Float32),
        # Shot type
        Field(name="shot_type_wrist", dtype=Int32),
        Field(name="shot_type_slap", dtype=Int32),
        Field(name="shot_type_snap", dtype=Int32),
        Field(name="shot_type_backhand", dtype=Int32),
        Field(name="shot_type_tip", dtype=Int32),
        Field(name="shot_type_wrap", dtype=Int32),
        Field(name="shot_type_deflection", dtype=Int32),
        # Pre-shot
        Field(name="is_rebound", dtype=Int32),
        Field(name="is_rush", dtype=Int32),
        Field(name="cross_ice_pass", dtype=Int32),
        Field(name="time_since_last_event", dtype=Float32),
        Field(name="distance_from_last_event", dtype=Float32),
        # Game state
        Field(name="score_diff", dtype=Int32),
        Field(name="is_5v5", dtype=Int32),
        Field(name="is_power_play", dtype=Int32),
        Field(name="is_shorthanded", dtype=Int32),
        Field(name="skater_advantage", dtype=Int32),
        Field(name="is_overtime", dtype=Int32),
        # Danger zone
        Field(name="danger_zone", dtype=Int32),
        Field(name="is_high_danger", dtype=Int32),
        # Context
        Field(name="is_home", dtype=Int32),
        Field(name="is_back_to_back", dtype=Int32),
        # Tracking
        Field(name="shooter_speed_mph", dtype=Float32),
        Field(name="shot_speed_mph", dtype=Float32),
    ],
    online=True,
    source=shots_source,
)

player_season_features_view = FeatureView(
    name="player_season_features",
    entities=[player_entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="total_shots", dtype=Int64),
        Field(name="total_goals", dtype=Int64),
        Field(name="shooting_pct", dtype=Float64),
        Field(name="high_danger_shots", dtype=Int64),
        Field(name="high_danger_pct", dtype=Float64),
        Field(name="rebound_shots", dtype=Int64),
        Field(name="rush_shots", dtype=Int64),
        Field(name="avg_shot_distance", dtype=Float64),
        Field(name="avg_shot_angle", dtype=Float64),
    ],
    online=True,
    source=player_stats_source,
)
