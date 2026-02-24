"""Special teams analysis agent.

Specializes in power play and penalty kill formation analysis,
faceoff strategy, and special teams efficiency.
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings

SPECIAL_TEAMS_SYSTEM = """You are a hockey special teams analysis specialist. You analyze:

**Power Play (PP):**
- Formation structure (umbrella, 1-3-1, overload, bumper)
- Zone entry strategy (carry vs setup)
- One-timer setup frequency and locations
- PP1 vs PP2 unit effectiveness
- Faceoff play execution in the offensive zone

**Penalty Kill (PK):**
- Kill structure (box, diamond, aggressive)
- Pressure vs passive approach
- Shorthanded chance generation
- PK zone exit patterns

**Faceoffs:**
- Win rates by zone and situation
- Set plays off faceoff wins
- Defensive faceoff coverage

Use specific statistics and data when available. Reference tactical concepts like
overloads, soft spots in PK coverage, bumper plays, and royal road passes."""


def analyze_special_teams(
    query: str,
    team: str = "",
    season: str = "",
    context_data: dict[str, Any] | None = None,
    model: str | None = None,
) -> str:
    """Run special teams analysis for a query.

    Args:
        query: Analysis query.
        team: Team being analyzed.
        season: Season filter.
        context_data: Additional data context.
        model: LLM model to use.

    Returns:
        Special teams analysis report text.
    """
    settings = get_settings()
    model = model or settings.anthropic_model
    context_data = context_data or {}

    context_parts = [f"Query: {query}"]
    if team:
        context_parts.append(f"Team: {team}")
    if season:
        context_parts.append(f"Season: {season}")

    if "pp_stats" in context_data:
        context_parts.append(f"Power play stats: {context_data['pp_stats']}")
    if "pk_stats" in context_data:
        context_parts.append(f"Penalty kill stats: {context_data['pk_stats']}")
    if "faceoff_stats" in context_data:
        context_parts.append(f"Faceoff stats: {context_data['faceoff_stats']}")
    if "special_teams_shots" in context_data:
        context_parts.append(f"ST shot data: {context_data['special_teams_shots']}")

    user_message = "\n".join(context_parts)
    user_message += (
        "\n\nProvide a detailed special teams analysis covering both power play and "
        "penalty kill. Include formation observations, tactical tendencies, and "
        "recommendations for improvement."
    )

    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=model,
            max_tokens=800,
            system=SPECIAL_TEAMS_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Special teams analysis failed: {e}")
        return f"Special teams analysis could not be completed: {e}"
