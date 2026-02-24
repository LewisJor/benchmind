"""Integration tests for Feast feature store."""

from __future__ import annotations

import pytest

from benchmind.features.feast_definitions import (
    player_entity,
    player_season_features_view,
    player_stats_source,
    shot_entity,
    shot_features_view,
    shots_source,
)


class TestFeastDefinitions:
    """Tests for Feast entity and feature view definitions."""

    def test_shot_entity_defined(self):
        assert shot_entity is not None
        assert shot_entity.name == "shot"

    def test_player_entity_defined(self):
        assert player_entity is not None
        assert player_entity.name == "player"

    def test_shot_features_view_defined(self):
        assert shot_features_view is not None

    def test_player_season_features_view_defined(self):
        assert player_season_features_view is not None

    def test_shots_source_defined(self):
        assert shots_source is not None

    def test_player_stats_source_defined(self):
        assert player_stats_source is not None
