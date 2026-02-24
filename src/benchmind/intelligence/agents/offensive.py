"""Offensive analysis agent.

Specializes in zone entries, shot generation, power play offense,
and xG production analysis.
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings

OFFENSIVE_SYSTEM = """You are a hockey offensive analysis specialist. You analyze:
- Zone entry patterns (carry-in vs dump-in success rates)
- Shot generation quality (xG, high-danger chances, slot shots)
- Offensive zone possession time and cycling
- Power play structure and execution
- Transition offense and rush opportunities
- Pre-shot movement patterns (cross-ice passes, one-timers)

Use specific statistics and data when available. Reference tactical concepts like
net-front presence, cycle play, shooting lanes, and screen placement. Provide
actionable insights that a coach could use for game planning."""


def analyze_offensive(
    query: str,
    team: str = "",
    season: str = "",
    context_data: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """Run offensive analysis for a query.

    Args:
        query: Analysis query.
        team: Team being analyzed.
        season: Season filter.
        context_data: Additional data context (stats, shots, etc.).
        model: LLM model to use.

    Returns:
        Offensive analysis report text.
    """
    settings = get_settings()
    model = model or settings.anthropic_model
    context_data = context_data or {}

    # Build context from available data
    context_parts = [f"Query: {query}"]
    if team:
        context_parts.append(f"Team: {team}")
    if season:
        context_parts.append(f"Season: {season}")

    # Add stats if available
    if "offensive_stats" in context_data:
        stats = context_data["offensive_stats"]
        context_parts.append(f"Team offensive stats: {stats}")
    if "shot_data" in context_data:
        context_parts.append(f"Shot data summary: {context_data['shot_data']}")
    if "xg_data" in context_data:
        context_parts.append(f"xG data: {context_data['xg_data']}")

    user_message = "\n".join(context_parts)
    user_message += (
        "\n\nProvide a detailed offensive analysis. Include specific tactical observations "
        "about shot generation patterns, zone entry effectiveness, and areas for improvement."
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=model,
            max_tokens=800,
            system=OFFENSIVE_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Offensive analysis failed: {e}")
        return f"Offensive analysis could not be completed: {e}"
