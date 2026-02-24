"""Pydantic request/response models for all API endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


# --- Health ---

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = ""
    model_version: str = ""


# --- xG ---

class ShotFeatures(BaseModel):
    """Input features for a single shot prediction."""

    x_coord: float = Field(..., description="X coordinate on the rink")
    y_coord: float = Field(..., description="Y coordinate on the rink")
    shot_type: str = Field(default="wrist", description="Shot type")
    distance_to_net: float | None = None
    angle_to_net: float | None = None
    is_rebound: bool = False
    is_rush: bool = False
    cross_ice_pass: bool = False
    shooter_speed_mph: float | None = None
    strength_state: str = "5v5"
    period: int = 1
    score_diff: int = 0
    is_home: bool = True


class XGPrediction(BaseModel):
    """xG prediction result."""

    xg: float = Field(..., description="Expected goals probability (0-1)")
    percentile: float | None = Field(None, description="Percentile among all shots")


class XGExplanation(BaseModel):
    """SHAP-based xG explanation."""

    xg: float
    base_value: float
    feature_contributions: list[FeatureContribution]
    narration: str = ""


class FeatureContribution(BaseModel):
    """A single SHAP feature contribution."""

    feature: str
    shap_value: float
    feature_value: float
    display_name: str = ""

# Fix forward reference
XGExplanation.model_rebuild()


class XGPredictRequest(BaseModel):
    """Request body for single shot prediction."""

    shot: ShotFeatures


class XGPredictResponse(BaseModel):
    """Response for single shot prediction."""

    prediction: XGPrediction
    explanation: XGExplanation | None = None


class GameXGRequest(BaseModel):
    """Request for all shots in a game."""

    game_id: int


class GameXGResponse(BaseModel):
    """Response with all shot predictions for a game."""

    game_id: int
    total_shots: int
    home_xg: float
    away_xg: float
    shots: list[dict] = Field(default_factory=list)


# --- Query ---

class QueryRequest(BaseModel):
    """Natural language query request."""

    query: str = Field(..., min_length=3, max_length=1000)
    team: str | None = None
    season: str | None = None


class QueryResponse(BaseModel):
    """Natural language query response."""

    query: str
    intent: str
    answer: str
    sources: list[dict] = Field(default_factory=list)
    sql_query: str | None = None


# --- Scout ---

class CompareRequest(BaseModel):
    """Player comparison request."""

    player_a: str = Field(..., description="First player name or ID")
    player_b: str = Field(..., description="Second player name or ID")
    season: str | None = None


class CompareResponse(BaseModel):
    """Player comparison response."""

    player_a: str
    player_b: str
    similarity_score: float | None = None
    comparison_report: str = ""
    stats_a: dict = Field(default_factory=dict)
    stats_b: dict = Field(default_factory=dict)


class ScoutReportRequest(BaseModel):
    """Scouting report request."""

    player_id: str | None = None
    player_name: str | None = None
    season: str | None = None


class ScoutReportResponse(BaseModel):
    """Scouting report response."""

    player_name: str
    report: str
    stats: dict = Field(default_factory=dict)
    similar_players: list[dict] = Field(default_factory=list)


class SimilarPlayersResponse(BaseModel):
    """Similar players response."""

    player_id: str
    similar: list[dict] = Field(default_factory=list)


class GameSummaryResponse(BaseModel):
    """Game summary response."""

    game_id: int
    summary: str
    home_team: str = ""
    away_team: str = ""
    score: str = ""
