"""Scout endpoints: player comparison, scouting reports, similar players, game summary."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from loguru import logger

from benchmind.serving.schemas import (
    CompareRequest,
    CompareResponse,
    GameSummaryResponse,
    ScoutReportResponse,
    SimilarPlayersResponse,
)

router = APIRouter(prefix="/scout", tags=["scout"])


@router.post("/compare", response_model=CompareResponse)
async def compare_players(request: CompareRequest) -> CompareResponse:
    """Compare two players using stats and embedding similarity."""
    try:
        from benchmind.intelligence.agents.graph import TacticalAnalysisGraph

        graph = TacticalAnalysisGraph()
        result = await graph.analyze(
            query=f"Compare {request.player_a} and {request.player_b}",
            player=request.player_a,
        )

        return CompareResponse(
            player_a=request.player_a,
            player_b=request.player_b,
            comparison_report=result.final_report,
        )
    except Exception as e:
        logger.error(f"Player comparison failed: {e}")
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e}")


@router.post("/report", response_model=ScoutReportResponse)
async def scouting_report(
    player_id: str | None = None,
    player_name: str | None = None,
    season: str | None = None,
) -> ScoutReportResponse:
    """Generate a full scouting report for a player."""
    if not player_id and not player_name:
        raise HTTPException(status_code=400, detail="player_id or player_name required")

    name = player_name or player_id or ""

    try:
        from benchmind.intelligence.agents.graph import TacticalAnalysisGraph

        graph = TacticalAnalysisGraph()
        result = await graph.analyze(
            query=f"Generate a scouting report for {name}",
            player=name,
            season=season or "",
        )

        return ScoutReportResponse(
            player_name=name,
            report=result.final_report,
        )
    except Exception as e:
        logger.error(f"Scouting report failed: {e}")
        raise HTTPException(status_code=500, detail=f"Scouting report failed: {e}")


@router.get("/similar/{player_id}", response_model=SimilarPlayersResponse)
async def similar_players(player_id: str, topn: int = 10) -> SimilarPlayersResponse:
    """Find similar players by Player2Vec embedding."""
    try:
        from benchmind.models.embeddings.player2vec import Player2Vec

        p2v = Player2Vec()
        p2v.load()
        similar = p2v.similar_players(player_id, topn=topn)

        return SimilarPlayersResponse(
            player_id=player_id,
            similar=[
                {"player_id": pid, "similarity": float(score)}
                for pid, score in similar
            ],
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Player2Vec model not trained. Run `make embeddings` first.",
        )
    except Exception as e:
        logger.error(f"Similar players lookup failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/game/{game_id}/summary", response_model=GameSummaryResponse)
async def game_summary(game_id: int) -> GameSummaryResponse:
    """Generate an LLM tactical summary for a game."""
    try:
        from benchmind.ingestion.nhl_api import NHLApiClient

        async with NHLApiClient() as client:
            landing = await client.get_game_landing(game_id)

        home_team = landing.get("homeTeam", {}).get("abbrev", "HOME")
        away_team = landing.get("awayTeam", {}).get("abbrev", "AWAY")
        home_score = landing.get("homeTeam", {}).get("score", 0)
        away_score = landing.get("awayTeam", {}).get("score", 0)

        from benchmind.intelligence.wordalisation.narrator import Narrator

        narrator = Narrator()
        summary = narrator.narrate_game(
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            home_shots=0,
            away_shots=0,
            home_xg=0.0,
            away_xg=0.0,
            key_shots="Data loading not yet implemented",
            period_breakdown="Data loading not yet implemented",
        )

        return GameSummaryResponse(
            game_id=game_id,
            summary=summary,
            home_team=home_team,
            away_team=away_team,
            score=f"{home_score}-{away_score}",
        )
    except Exception as e:
        logger.error(f"Game summary failed: {e}")
        raise HTTPException(status_code=500, detail=f"Game summary failed: {e}")
