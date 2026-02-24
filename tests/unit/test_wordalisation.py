"""Tests for the wordalisation (narration) engine."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from benchmind.intelligence.wordalisation.templates import (
    FEATURE_TEMPLATES,
    get_feature_narrative,
)


class TestFeatureTemplates:
    """Tests for feature narrative templates."""

    def test_templates_exist(self):
        assert len(FEATURE_TEMPLATES) > 0
        assert "distance_to_net" in FEATURE_TEMPLATES

    def test_template_structure(self):
        for feature, template in FEATURE_TEMPLATES.items():
            assert "condition" in template, f"Missing 'condition' in {feature}"
            assert "positive" in template, f"Missing 'positive' in {feature}"
            assert "negative" in template, f"Missing 'negative' in {feature}"

    def test_get_feature_narrative_positive(self):
        result = get_feature_narrative(
            feature="distance_to_net",
            shap_value=0.05,
            feature_value=10.0,
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_feature_narrative_negative(self):
        result = get_feature_narrative(
            feature="distance_to_net",
            shap_value=-0.05,
            feature_value=60.0,
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_feature_narrative_unknown_feature(self):
        result = get_feature_narrative(
            feature="unknown_feature",
            shap_value=0.01,
            feature_value=1.0,
        )
        # Should return empty string or generic fallback
        assert isinstance(result, str)


class TestNarrator:
    """Tests for the Narrator class."""

    @patch("benchmind.intelligence.wordalisation.narrator.get_settings")
    def test_narrator_init(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        from benchmind.intelligence.wordalisation.narrator import Narrator

        narrator = Narrator()
        assert narrator.model == "claude-sonnet-4-5-20250929"

    @patch("benchmind.intelligence.wordalisation.narrator.get_settings")
    def test_narrate_shot_template_fallback(
        self, mock_settings, sample_shap_explanation
    ):
        """When LLM fails, narrator should fall back to template-based narration."""
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="",
        )
        from benchmind.intelligence.wordalisation.narrator import Narrator

        narrator = Narrator()
        # Force LLM failure by not providing a real API key
        narrator._client = MagicMock()
        narrator._client.messages.create.side_effect = Exception("API error")

        result = narrator.narrate_shot(sample_shap_explanation)
        assert isinstance(result, str)
        assert len(result) > 0
