"""Player comparison and scouting report agent.

Specializes in player evaluation, comparisons using embedding similarity,
and generating comprehensive scouting reports.
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings

SCOUT_SYSTEM = """You are a professional hockey scout and player evaluator. You provide:

**Scouting Reports:**
- Player profile and role identification
- Offensive and defensive skill assessment
- Skating, hockey IQ, and compete level evaluation
- Statistical production analysis (goals, assists, xG, shot metrics)
- Comparable players based on style and production
- Projection and development trajectory

**Player Comparisons:**
- Statistical comparison with context (ice time, team quality, role)
- Style comparison (power forward, playmaker, two-way, etc.)
- Strengths and weaknesses of each player
- Value assessment (cost vs production)

Use specific statistics and player embedding similarities when available.
Structure reports clearly with sections. Be objective and evidence-based.
Reference hockey archetypes and comparable players throughout history."""


def analyze_scout(
    query: str,
    player: str = "",
    team: str = "",
    season: str = "",
    context_data: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """Run scouting analysis for a query.

    Args:
        query: Analysis query.
        player: Primary player being evaluated.
        team: Team context.
        season: Season filter.
        context_data: Additional data context.
        model: LLM model to use.

    Returns:
        Scouting report text.
    """
    settings = get_settings()
    model = model or settings.anthropic_model
    context_data = context_data or {}

    context_parts = [f"Query: {query}"]
    if player:
        context_parts.append(f"Player: {player}")
    if team:
        context_parts.append(f"Team: {team}")
    if season:
        context_parts.append(f"Season: {season}")

    if "player_stats" in context_data:
        context_parts.append(f"Player stats: {context_data['player_stats']}")
    if "similar_players" in context_data:
        context_parts.append(f"Similar players (by embedding): {context_data['similar_players']}")
    if "comparison_stats" in context_data:
        context_parts.append(f"Comparison stats: {context_data['comparison_stats']}")
    if "career_trajectory" in context_data:
        context_parts.append(f"Career trajectory: {context_data['career_trajectory']}")

    user_message = "\n".join(context_parts)
    user_message += (
        "\n\nProvide a detailed scouting report or player comparison. "
        "Include statistical evidence, style analysis, comparable players, "
        "and an overall assessment."
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            system=SCOUT_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Scout analysis failed: {e}")
        return f"Scouting analysis could not be completed: {e}"
