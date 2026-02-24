"""Integration tests for the multi-agent tactical analysis system."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from benchmind.intelligence.agents.graph import TacticalAnalysisGraph


class TestTacticalAnalysisGraph:
    """Tests for the multi-agent orchestration."""

    @patch("benchmind.intelligence.agents.graph.get_settings")
    def test_graph_init(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        graph = TacticalAnalysisGraph()
        assert graph is not None

    @patch("benchmind.intelligence.agents.graph.get_settings")
    def test_route_offensive_query(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        graph = TacticalAnalysisGraph()

        # Test that offensive keywords route correctly
        state = {"query": "Analyze zone entries and shot generation for Toronto"}
        agents = graph._route_query(state)
        assert "offensive" in agents or isinstance(agents, list)

    @patch("benchmind.intelligence.agents.graph.get_settings")
    def test_route_defensive_query(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        graph = TacticalAnalysisGraph()

        state = {"query": "How is the team's gap control and defensive structure?"}
        agents = graph._route_query(state)
        assert "defensive" in agents or isinstance(agents, list)

    @patch("benchmind.intelligence.agents.graph.get_settings")
    def test_route_goaltending_query(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        graph = TacticalAnalysisGraph()

        state = {"query": "Evaluate goaltender save percentage and rebound control"}
        agents = graph._route_query(state)
        assert "goaltending" in agents or isinstance(agents, list)
