"""LangChain retriever with metadata filtering for hockey data."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from loguru import logger
from pydantic import Field

from benchmind.config import get_settings


class HockeyRetriever(BaseRetriever):
    """Retriever for hockey data with metadata filtering.

    Wraps PGVector with convenience methods for filtering by
    team, date range, doc type, and other hockey-specific metadata.
    """

    store: Any = Field(default=None, exclude=True)
    collection_name: str = "benchmind_hockey"
    k: int = 5

    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, collection_name: str | None = None, k: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        settings = get_settings()
        self.collection_name = collection_name or "benchmind_hockey"
        self.k = k
        embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
            dimensions=settings.embedding_dimensions,
        )
        self.store = PGVector(
            embeddings=embeddings,
            collection_name=self.collection_name,
            connection=settings.database_url,
            use_jsonb=True,
        )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
    ) -> list[Document]:
        """Retrieve relevant documents for a query."""
        return self.store.similarity_search(query, k=self.k)

    def search_with_filter(
        self,
        query: str,
        doc_type: str | None = None,
        team: str | None = None,
        season: str | None = None,
        k: int | None = None,
    ) -> list[Document]:
        """Search with metadata filters.

        Args:
            query: Search query text.
            doc_type: Filter by document type (game_summary, player_season, shot_sequence).
            team: Filter by team (matches home_team, away_team, or team).
            season: Filter by season.
            k: Number of results to return.
        """
        filter_dict: dict[str, Any] = {}
        if doc_type:
            filter_dict["doc_type"] = doc_type
        if season:
            filter_dict["season"] = season

        results = self.store.similarity_search(
            query,
            k=k or self.k,
            filter=filter_dict if filter_dict else None,
        )

        # Post-filter by team (since team could be in home_team, away_team, or team)
        if team:
            team_lower = team.lower()
            results = [
                doc
                for doc in results
                if team_lower in str(doc.metadata.get("home_team", "")).lower()
                or team_lower in str(doc.metadata.get("away_team", "")).lower()
                or team_lower in str(doc.metadata.get("team", "")).lower()
            ]

        return results

    def search_games(
        self,
        query: str,
        team: str | None = None,
        season: str | None = None,
        k: int = 5,
    ) -> list[Document]:
        """Search game summary documents."""
        return self.search_with_filter(
            query, doc_type="game_summary", team=team, season=season, k=k
        )

    def search_players(
        self,
        query: str,
        team: str | None = None,
        season: str | None = None,
        k: int = 5,
    ) -> list[Document]:
        """Search player season documents."""
        return self.search_with_filter(
            query, doc_type="player_season", team=team, season=season, k=k
        )

    def search_shots(
        self,
        query: str,
        season: str | None = None,
        k: int = 5,
    ) -> list[Document]:
        """Search shot sequence documents."""
        return self.search_with_filter(
            query, doc_type="shot_sequence", season=season, k=k
        )
