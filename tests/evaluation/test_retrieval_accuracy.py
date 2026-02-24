"""Evaluation tests for RAG retrieval accuracy."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from benchmind.intelligence.rag.query_engine import QueryEngine


class TestRetrievalAccuracy:
    """Tests for RAG retrieval quality.

    These tests validate the query routing and context formatting
    without requiring a live vector store or LLM.
    """

    @pytest.fixture
    def mock_engine(self):
        """Create a query engine with mocked retriever."""
        with __import__("unittest.mock", fromlist=["patch"]).patch(
            "benchmind.intelligence.rag.query_engine.get_settings"
        ) as mock_settings:
            mock_settings.return_value = MagicMock(
                anthropic_model="claude-sonnet-4-5-20250929",
                anthropic_api_key="test-key",
            )
            retriever = MagicMock()
            engine = QueryEngine(retriever=retriever)
            return engine

    def test_intent_classification_categories(self, mock_engine):
        """Intent classifier should return valid categories."""
        valid_intents = {"structured", "analytical", "comparison", "lookup"}

        # Mock the LLM to return each intent
        for intent in valid_intents:
            mock_response = MagicMock()
            mock_response.content = [MagicMock(text=intent)]
            mock_engine._client = MagicMock()
            mock_engine._client.messages.create.return_value = mock_response

            result = mock_engine._classify_intent("test query")
            assert result in valid_intents

    def test_invalid_intent_falls_back(self, mock_engine):
        """Invalid intent classification should fall back to analytical."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="invalid_type")]
        mock_engine._client = MagicMock()
        mock_engine._client.messages.create.return_value = mock_response

        result = mock_engine._classify_intent("test query")
        assert result == "analytical"

    def test_context_formatting_preserves_content(self, mock_engine):
        """Context formatting should preserve document content."""
        docs = [
            MagicMock(
                page_content="McDavid scored 64 goals in 2023-24",
                metadata={"type": "player", "team": "EDM"},
            ),
            MagicMock(
                page_content="Matthews scored 69 goals in 2023-24",
                metadata={"type": "player", "team": "TOR"},
            ),
        ]

        context = QueryEngine._format_context(docs)
        assert "McDavid" in context
        assert "Matthews" in context
        assert "Source 1" in context
        assert "Source 2" in context

    def test_empty_context_handled(self, mock_engine):
        """Empty retrieval should return informative message."""
        result = mock_engine._synthesize_answer("Who is the best?", "")
        assert "don't have enough data" in result.lower()

    def test_context_includes_metadata(self, mock_engine):
        """Context should include metadata for provenance."""
        doc = MagicMock(
            page_content="Test content",
            metadata={"type": "game", "team": "BOS", "season": "2023-24"},
        )
        context = QueryEngine._format_context([doc])
        assert "game" in context
        assert "BOS" in context
