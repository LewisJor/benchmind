"""Tests for data ingestion clients."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from benchmind.ingestion.moneypuck import MoneyPuckClient, clean_shots
from benchmind.ingestion.nhl_api import NHLApiClient


class TestNHLApiClient:
    """Tests for NHL API client."""

    @pytest.mark.asyncio
    async def test_client_init(self):
        with patch("benchmind.ingestion.nhl_api.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                nhl_api_base_url="https://api-web.nhle.com/v1",
                nhl_stats_api_base_url="https://api.nhle.com/stats/rest/en",
            )
            client = NHLApiClient()
            assert client.base_url == "https://api-web.nhle.com/v1"

    @pytest.mark.asyncio
    async def test_get_schedule(self):
        with patch("benchmind.ingestion.nhl_api.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                nhl_api_base_url="https://api-web.nhle.com/v1",
                nhl_stats_api_base_url="https://api.nhle.com/stats/rest/en",
            )
            client = NHLApiClient()
            mock_client = AsyncMock()
            mock_response = MagicMock()
            mock_response.json.return_value = {"gameWeek": []}
            mock_response.raise_for_status = MagicMock()
            mock_client.get.return_value = mock_response
            client._client = mock_client

            result = await client.get_schedule("2024-01-15")
            assert "gameWeek" in result


class TestMoneyPuckClient:
    """Tests for MoneyPuck client."""

    def test_clean_shots_creates_target(self):
        df = pd.DataFrame(
            {
                "goal": [1, 0, 0, 1, 0],
                "xCordAdjusted": [50.0, 60.0, 70.0, 45.0, 80.0],
                "yCordAdjusted": [10.0, -5.0, 0.0, 20.0, -15.0],
                "shotType": ["Wrist", "Slap", "Snap", "Backhand", "Tip-In"],
            }
        )
        result = clean_shots(df)
        assert "is_goal" in result.columns
        assert result["is_goal"].dtype == int

    def test_clean_shots_standardizes_shot_types(self):
        df = pd.DataFrame(
            {
                "goal": [0, 0, 0],
                "xCordAdjusted": [50.0, 60.0, 70.0],
                "yCordAdjusted": [10.0, -5.0, 0.0],
                "shotType": ["Wrist", "Tip-In", "Wrap-around"],
            }
        )
        result = clean_shots(df)
        assert all(st.islower() or st == st.lower() for st in result["shotType"])

    def test_clean_shots_handles_empty(self):
        df = pd.DataFrame(
            columns=["goal", "xCordAdjusted", "yCordAdjusted", "shotType"]
        )
        result = clean_shots(df)
        assert len(result) == 0
