"""Goaltender evaluation agent.

Specializes in save quality analysis, rebound control, movement patterns,
and goals saved above expected (GSAx).
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings

GOALTENDING_SYSTEM = """You are a hockey goaltending analysis specialist. You analyze:
- Save percentage by shot type (wrist, slap, snap, backhand, deflection)
- Save percentage by danger zone (high, medium, low)
- Goals Saved Above Expected (GSAx) — the gold standard goalie metric
- Rebound control (rebound goals allowed, rebound rate)
- Lateral movement efficiency (cross-ice saves)
- Positioning and depth (butterfly, stand-up hybrid)
- Performance splits (home/away, score state, period)
- Tracking stats (reaction time, recovery speed)

Use specific statistics and data when available. Reference technical concepts like
depth management, post integration, telescoping, and reading plays through traffic.
Provide actionable scouting insights."""


def analyze_goaltending(
    query: str,
    team: str = "",
    season: str = "",
    context_data: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """Run goaltending analysis for a query.

    Args:
        query: Analysis query.
        team: Team being analyzed.
        season: Season filter.
        context_data: Additional data context.
        model: LLM model to use.

    Returns:
        Goaltending analysis report text.
    """
    settings = get_settings()
    model = model or settings.anthropic_model
    context_data = context_data or {}

    context_parts = [f"Query: {query}"]
    if team:
        context_parts.append(f"Team: {team}")
    if season:
        context_parts.append(f"Season: {season}")

    if "goalie_stats" in context_data:
        context_parts.append(f"Goalie stats: {context_data['goalie_stats']}")
    if "sv_pct_by_type" in context_data:
        context_parts.append(f"SV% by shot type: {context_data['sv_pct_by_type']}")
    if "sv_pct_by_danger" in context_data:
        context_parts.append(f"SV% by danger zone: {context_data['sv_pct_by_danger']}")
    if "gsax" in context_data:
        context_parts.append(f"GSAx: {context_data['gsax']}")

    user_message = "\n".join(context_parts)
    user_message += (
        "\n\nProvide a detailed goaltending evaluation. Include analysis of "
        "save quality, rebound control, specific tendencies by shot type, "
        "and overall assessment of the goaltender's performance."
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=model,
            max_tokens=800,
            system=GOALTENDING_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Goaltending analysis failed: {e}")
        return f"Goaltending analysis could not be completed: {e}"
