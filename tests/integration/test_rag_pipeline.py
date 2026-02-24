"""Integration tests for the RAG pipeline."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from benchmind.intelligence.rag.query_engine import QueryEngine, QueryResult


class TestQueryEngine:
    """Integration tests for the query engine."""

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_engine_init(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        engine = QueryEngine(retriever=MagicMock())
        assert engine.model == "claude-sonnet-4-5-20250929"

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_classify_intent_structured(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        engine = QueryEngine(retriever=MagicMock())

        # Mock the LLM response
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="structured")]
        mock_client.messages.create.return_value = mock_response
        engine._client = mock_client

        result = engine._classify_intent("How many goals did McDavid score?")
        assert result == "structured"

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_classify_intent_fallback(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        engine = QueryEngine(retriever=MagicMock())

        # Mock LLM failure
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("API error")
        engine._client = mock_client

        result = engine._classify_intent("Some query")
        assert result == "analytical"  # Default fallback

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_format_context_empty(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        result = QueryEngine._format_context([])
        assert result == ""

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_format_context_with_docs(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        docs = [
            MagicMock(
                page_content="Test content",
                metadata={"type": "game", "team": "TOR"},
            )
        ]
        result = QueryEngine._format_context(docs)
        assert "Test content" in result
        assert "Source 1" in result

    @patch("benchmind.intelligence.rag.query_engine.get_settings")
    def test_synthesize_no_context(self, mock_settings):
        mock_settings.return_value = MagicMock(
            anthropic_model="claude-sonnet-4-5-20250929",
            anthropic_api_key="test-key",
        )
        engine = QueryEngine(retriever=MagicMock())
        result = engine._synthesize_answer("test query", "")
        assert "don't have enough data" in result.lower()
