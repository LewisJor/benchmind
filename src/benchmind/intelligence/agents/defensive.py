"""Defensive analysis agent.

Specializes in gap control, transition defense, penalty kill,
and defensive zone coverage analysis.
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings

DEFENSIVE_SYSTEM = """You are a hockey defensive analysis specialist. You analyze:
- Defensive zone coverage (man-to-man vs zone concepts)
- Gap control and neutral zone play
- Transition defense and rush suppression
- Shot suppression quality (xG against, high-danger chances against)
- Penalty kill structure and execution
- Defensive breakdowns and vulnerability patterns
- Controlled zone exit rates

Use specific statistics and data when available. Reference tactical concepts like
gap distance, stick positioning, lane denial, and box structure. Provide actionable
insights focused on defensive improvements."""


def analyze_defensive(
    query: str,
    team: str = "",
    season: str = "",
    context_data: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """Run defensive analysis for a query.

    Args:
        query: Analysis query.
        team: Team being analyzed.
        season: Season filter.
        context_data: Additional data context.
        model: LLM model to use.

    Returns:
        Defensive analysis report text.
    """
    settings = get_settings()
    model = model or settings.anthropic_model
    context_data = context_data or {}

    context_parts = [f"Query: {query}"]
    if team:
        context_parts.append(f"Team: {team}")
    if season:
        context_parts.append(f"Season: {season}")

    if "defensive_stats" in context_data:
        context_parts.append(f"Team defensive stats: {context_data['defensive_stats']}")
    if "against_data" in context_data:
        context_parts.append(f"Against data: {context_data['against_data']}")
    if "xga_data" in context_data:
        context_parts.append(f"xGA data: {context_data['xga_data']}")

    user_message = "\n".join(context_parts)
    user_message += (
        "\n\nProvide a detailed defensive analysis. Include tactical observations about "
        "shot suppression, defensive zone coverage, transition defense, and vulnerabilities."
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=model,
            max_tokens=800,
            system=DEFENSIVE_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Defensive analysis failed: {e}")
        return f"Defensive analysis could not be completed: {e}"
