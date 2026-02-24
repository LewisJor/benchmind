"""Tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from benchmind.serving.api import create_app


@pytest.fixture
def client():
    """Create a test client for the API."""
    with patch("benchmind.serving.api.get_settings") as mock_settings:
        mock_settings.return_value = MagicMock(
            api_key="",
            cors_origins=["*"],
            rate_limit="1000/minute",
            models_dir=MagicMock(
                __truediv__=lambda self, x: MagicMock(exists=lambda: False)
            ),
            xg_model_version="test",
            debug=False,
        )
        with patch("benchmind.serving.middleware.get_settings", mock_settings):
            app = create_app()
            with TestClient(app) as test_client:
                yield test_client


class TestHealthEndpoint:
    """Tests for /api/v1/health."""

    def test_health_returns_ok(self, client: TestClient):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_health_includes_version(self, client: TestClient):
        response = client.get("/api/v1/health")
        data = response.json()
        assert "version" in data


class TestXGEndpoints:
    """Tests for /api/v1/xg endpoints."""

    def test_predict_returns_503_without_model(self, client: TestClient):
        response = client.post(
            "/api/v1/xg/predict",
            json={
                "shot": {
                    "x_coord": 50.0,
                    "y_coord": 10.0,
                    "shot_type": "wrist",
                }
            },
        )
        # Should return 503 since no model is loaded
        assert response.status_code == 503


class TestQueryEndpoint:
    """Tests for /api/v1/query."""

    def test_query_validation_empty(self, client: TestClient):
        response = client.post(
            "/api/v1/query",
            json={"query": "ab"},  # Too short (min_length=3)
        )
        assert response.status_code == 422

    def test_query_validation_valid(self, client: TestClient):
        # This will fail at the LLM level but should pass validation
        response = client.post(
            "/api/v1/query",
            json={"query": "Who leads the league in goals?"},
        )
        # May return 500 due to no LLM/DB, but should not be 422
        assert response.status_code != 422


class TestScoutEndpoints:
    """Tests for /api/v1/scout endpoints."""

    def test_compare_validation(self, client: TestClient):
        response = client.post(
            "/api/v1/scout/compare",
            json={
                "player_a": "Connor McDavid",
                "player_b": "Auston Matthews",
            },
        )
        # Should not be a validation error
        assert response.status_code != 422
