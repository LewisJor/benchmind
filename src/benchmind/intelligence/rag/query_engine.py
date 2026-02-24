"""Natural language query engine for hockey data.

Routes queries through intent classification → appropriate handler:
- Structured queries → NL-to-SQL → database
- Analytical queries → vector search + LLM synthesis
- Comparison queries → vector search + comparison LLM
- Lookup queries → direct search
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import anthropic
from loguru import logger

from benchmind.config import get_settings
from benchmind.intelligence.rag.prompts import (
    INTENT_CLASSIFICATION_PROMPT,
    NL_TO_SQL_SYSTEM,
    NL_TO_SQL_USER,
    RAG_SYNTHESIS_SYSTEM,
    RAG_SYNTHESIS_USER,
)
from benchmind.intelligence.rag.retriever import HockeyRetriever


@dataclass
class QueryResult:
    """Result of a natural language query."""

    query: str
    intent: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    sql_query: str | None = None
    confidence: float = 0.0


class QueryEngine:
    """Natural language query engine over hockey data.

    Routes queries through:
    1. Intent classification (structured, analytical, comparison, lookup)
    2. Appropriate handler based on intent
    3. LLM synthesis of retrieved context into answer
    """

    def __init__(
        self,
        retriever: HockeyRetriever | None = None,
        model: str | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.anthropic_model
        self.retriever = retriever or HockeyRetriever()
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            settings = get_settings()
            self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return self._client

    async def query(self, question: str) -> QueryResult:
        """Process a natural language hockey analytics query.

        Args:
            question: User's natural language question.

        Returns:
            QueryResult with answer, sources, and metadata.
        """
        logger.info(f"Processing query: {question}")

        # Step 1: Classify intent
        intent = self._classify_intent(question)
        logger.info(f"Classified intent: {intent}")

        # Step 2: Route to appropriate handler
        if intent == "structured":
            result = self._handle_structured_query(question)
        elif intent == "comparison":
            result = self._handle_comparison_query(question)
        elif intent == "analytical":
            result = self._handle_analytical_query(question)
        else:
            result = self._handle_lookup_query(question)

        result.intent = intent
        return result

    def _classify_intent(self, query: str) -> str:
        """Classify the query intent using LLM."""
        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=20,
                messages=[
                    {
                        "role": "user",
                        "content": INTENT_CLASSIFICATION_PROMPT.format(query=query),
                    }
                ],
            )
            intent = response.content[0].text.strip().lower()
            if intent in ("structured", "analytical", "comparison", "lookup"):
                return intent
            return "analytical"  # Default fallback
        except Exception as e:
            logger.warning(f"Intent classification failed: {e}")
            return "analytical"

    def _handle_structured_query(self, query: str) -> QueryResult:
        """Handle queries that map to SQL."""
        # Generate SQL
        sql_query = self._generate_sql(query)
        logger.info(f"Generated SQL: {sql_query}")

        # For now, retrieve context from vector store as fallback
        # In production, this would execute the SQL query
        docs = self.retriever.search_with_filter(query, k=5)
        context = self._format_context(docs)
        answer = self._synthesize_answer(query, context)

        return QueryResult(
            query=query,
            intent="structured",
            answer=answer,
            sources=[doc.metadata for doc in docs],
            sql_query=sql_query,
            confidence=0.8,
        )

    def _handle_analytical_query(self, query: str) -> QueryResult:
        """Handle analytical queries requiring data synthesis."""
        docs = self.retriever.search_with_filter(query, k=8)
        context = self._format_context(docs)
        answer = self._synthesize_answer(query, context)

        return QueryResult(
            query=query,
            intent="analytical",
            answer=answer,
            sources=[doc.metadata for doc in docs],
            confidence=0.7,
        )

    def _handle_comparison_query(self, query: str) -> QueryResult:
        """Handle player/team comparison queries."""
        docs = self.retriever.search_players(query, k=10)
        context = self._format_context(docs)
        answer = self._synthesize_answer(query, context)

        return QueryResult(
            query=query,
            intent="comparison",
            answer=answer,
            sources=[doc.metadata for doc in docs],
            confidence=0.7,
        )

    def _handle_lookup_query(self, query: str) -> QueryResult:
        """Handle simple factual lookups."""
        docs = self.retriever.search_with_filter(query, k=3)
        context = self._format_context(docs)
        answer = self._synthesize_answer(query, context)

        return QueryResult(
            query=query,
            intent="lookup",
            answer=answer,
            sources=[doc.metadata for doc in docs],
            confidence=0.9,
        )

    def _generate_sql(self, query: str) -> str:
        """Generate SQL from natural language query."""
        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=300,
                system=NL_TO_SQL_SYSTEM,
                messages=[
                    {"role": "user", "content": NL_TO_SQL_USER.format(query=query)}
                ],
            )
            return response.content[0].text.strip()
        except Exception as e:
            logger.warning(f"SQL generation failed: {e}")
            return ""

    def _synthesize_answer(self, query: str, context: str) -> str:
        """Synthesize an answer from retrieved context using LLM."""
        if not context:
            return "I don't have enough data to answer that question. Please try a more specific query."

        try:
            client = self._get_client()
            response = client.messages.create(
                model=self.model,
                max_tokens=500,
                system=RAG_SYNTHESIS_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": RAG_SYNTHESIS_USER.format(
                            query=query, context=context
                        ),
                    }
                ],
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Answer synthesis failed: {e}")
            return f"Error generating answer: {e}"

    @staticmethod
    def _format_context(docs: list[Any]) -> str:
        """Format retrieved documents into context string."""
        if not docs:
            return ""
        parts = []
        for i, doc in enumerate(docs, 1):
            metadata_str = ", ".join(f"{k}: {v}" for k, v in doc.metadata.items())
            parts.append(f"[Source {i}] ({metadata_str})\n{doc.page_content}")
        return "\n\n".join(parts)
