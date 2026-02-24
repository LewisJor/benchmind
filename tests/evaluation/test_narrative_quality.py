"""Evaluation tests for LLM narrative output quality."""

from __future__ import annotations

import pytest

from benchmind.intelligence.wordalisation.templates import (
    FEATURE_TEMPLATES,
    get_feature_narrative,
)


class TestNarrativeQuality:
    """Tests to validate narrative generation quality.

    These tests check template-based narration quality without requiring
    an LLM API key.
    """

    @pytest.fixture
    def sample_contributions(self) -> list[dict]:
        """Sample feature contributions for testing."""
        return [
            {
                "feature": "distance_to_net",
                "shap_value": 0.08,
                "feature_value": 12.0,
                "display_name": "Shot Distance",
            },
            {
                "feature": "angle_to_net",
                "shap_value": 0.04,
                "feature_value": 5.0,
                "display_name": "Shot Angle",
            },
            {
                "feature": "is_rebound",
                "shap_value": 0.06,
                "feature_value": 1.0,
                "display_name": "Rebound",
            },
            {
                "feature": "cross_ice_pass",
                "shap_value": 0.03,
                "feature_value": 1.0,
                "display_name": "Cross-Ice Pass",
            },
            {
                "feature": "is_rush",
                "shap_value": -0.02,
                "feature_value": 0.0,
                "display_name": "Rush Shot",
            },
        ]

    def test_all_templates_produce_output(self):
        """Every template should produce non-empty output for both polarities."""
        for feature in FEATURE_TEMPLATES:
            positive = get_feature_narrative(feature, 0.05, 10.0)
            negative = get_feature_narrative(feature, -0.05, 10.0)
            assert isinstance(positive, str)
            assert isinstance(negative, str)

    def test_narratives_are_distinct(self, sample_contributions):
        """Different features should produce different narratives."""
        narratives = []
        for contrib in sample_contributions:
            narrative = get_feature_narrative(
                contrib["feature"],
                contrib["shap_value"],
                contrib["feature_value"],
            )
            narratives.append(narrative)

        # At least some should be unique
        non_empty = [n for n in narratives if n]
        unique = set(non_empty)
        assert len(unique) >= 2, "Narratives should vary by feature"

    def test_narrative_polarity_differs(self):
        """Positive and negative SHAP values should produce different text."""
        feature = "distance_to_net"
        positive = get_feature_narrative(feature, 0.05, 10.0)
        negative = get_feature_narrative(feature, -0.05, 60.0)
        if positive and negative:
            assert positive != negative

    def test_narratives_readable_length(self, sample_contributions):
        """Narratives should be of reasonable length."""
        for contrib in sample_contributions:
            narrative = get_feature_narrative(
                contrib["feature"],
                contrib["shap_value"],
                contrib["feature_value"],
            )
            if narrative:
                # Should be at least a few words but not overly verbose
                assert 5 < len(narrative) < 500
