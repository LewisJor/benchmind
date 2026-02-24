"""Main narrator: converts SHAP output to coach-readable tactical text.

Combines template-based narration with LLM-powered synthesis for
rich, contextual shot explanations and game summaries.
"""

from __future__ import annotations

from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings
from benchmind.intelligence.wordalisation.prompts import (
    GAME_SUMMARY_SYSTEM,
    GAME_SUMMARY_USER,
    PLAYER_COMPARISON_SYSTEM,
    PLAYER_COMPARISON_USER,
    SCOUTING_REPORT_SYSTEM,
    SCOUTING_REPORT_USER,
    SHOT_NARRATION_SYSTEM,
    SHOT_NARRATION_USER,
)
from benchmind.intelligence.wordalisation.templates import get_feature_narrative


class Narrator:
    """Generates natural language narrations from SHAP explanations and game data."""

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        self.model = model or settings.anthropic_model
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            settings = get_settings()
            self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return self._client

    def narrate_shot(self, explanation: dict[str, Any]) -> str:
        """Generate a natural language narration for a shot's xG prediction.

        Args:
            explanation: Output from benchmind.models.xg.explain.explain_shot().
                         Contains xg, base_value, feature_contributions.

        Returns:
            Natural language narration string.
        """
        xg = explanation["xg"]
        base = explanation["base_value"]
        contributions = explanation.get("feature_contributions", [])

        # Build template-based narratives for top features
        template_parts = []
        for contrib in contributions[:8]:
            narrative = get_feature_narrative(
                contrib["feature"],
                contrib["feature_value"],
                contrib["shap_value"],
            )
            if narrative:
                template_parts.append(narrative)

        # Separate positive and negative contributions
        positive = [
            c for c in contributions if c["shap_value"] > 0
        ][:5]
        negative = [
            c for c in contributions if c["shap_value"] < 0
        ][:5]

        positive_text = "\n".join(
            f"- {c['feature']}: +{c['shap_value']:.3f} (value: {c['feature_value']:.2f})"
            for c in positive
        ) or "None significant"

        negative_text = "\n".join(
            f"- {c['feature']}: {c['shap_value']:.3f} (value: {c['feature_value']:.2f})"
            for c in negative
        ) or "None significant"

        template_text = " ".join(template_parts) if template_parts else "No template context available."

        # Call Claude for synthesis
        prompt = SHOT_NARRATION_USER.format(
            xg=xg,
            xg_pct=xg * 100,
            base_value=base,
            base_pct=base * 100,
            positive_factors=positive_text,
            negative_factors=negative_text,
            template_narratives=template_text,
        )

        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=300,
                system=SHOT_NARRATION_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.warning(f"LLM narration failed, falling back to template: {e}")
            return self._template_only_narration(explanation, template_parts)

    def narrate_game(
        self,
        home_team: str,
        away_team: str,
        home_score: int,
        away_score: int,
        home_shots: int,
        away_shots: int,
        home_xg: float,
        away_xg: float,
        key_shots: str,
        period_breakdown: str,
    ) -> str:
        """Generate a tactical game summary."""
        prompt = GAME_SUMMARY_USER.format(
            home_team=home_team,
            away_team=away_team,
            home_score=home_score,
            away_score=away_score,
            home_shots=home_shots,
            away_shots=away_shots,
            home_xg=home_xg,
            away_xg=away_xg,
            key_shots=key_shots,
            period_breakdown=period_breakdown,
        )

        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=800,
            system=GAME_SUMMARY_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def narrate_scouting_report(
        self,
        player_name: str,
        position: str,
        team: str,
        season: str,
        stats_block: str,
        similar_players: str,
    ) -> str:
        """Generate an LLM-powered scouting report."""
        prompt = SCOUTING_REPORT_USER.format(
            player_name=player_name,
            position=position,
            team=team,
            season=season,
            stats_block=stats_block,
            similar_players=similar_players,
        )

        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=SCOUTING_REPORT_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def narrate_comparison(
        self,
        player_a_name: str,
        team_a: str,
        stats_a: str,
        player_b_name: str,
        team_b: str,
        stats_b: str,
        similarity_score: float,
    ) -> str:
        """Generate a player comparison analysis."""
        prompt = PLAYER_COMPARISON_USER.format(
            player_a_name=player_a_name,
            team_a=team_a,
            stats_a=stats_a,
            player_b_name=player_b_name,
            team_b=team_b,
            stats_b=stats_b,
            similarity_score=similarity_score,
        )

        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=800,
            system=PLAYER_COMPARISON_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    @staticmethod
    def _template_only_narration(
        explanation: dict[str, Any],
        template_parts: list[str],
    ) -> str:
        """Fallback narration using templates only (no LLM)."""
        xg = explanation["xg"]
        base = explanation["base_value"]

        parts = [
            f"This shot had a {xg:.1%} probability of scoring — "
            f"{'well above' if xg > base * 2 else 'above' if xg > base else 'near'} "
            f"the league average of {base:.1%}."
        ]

        if template_parts:
            main_factors = template_parts[:3]
            parts.append(
                "The primary drivers were: " + "; ".join(main_factors) + "."
            )

        return " ".join(parts)
