"""pgvector index builder for hockey data.

Chunks and indexes game summaries, player seasons, and shot sequences
into a PostgreSQL pgvector store for semantic search.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from loguru import logger

from benchmind.config import get_settings


class HockeyIndexer:
    """Builds and maintains the pgvector index for hockey data."""

    COLLECTION_NAME = "benchmind_hockey"

    def __init__(self, collection_name: str | None = None) -> None:
        settings = get_settings()
        self.collection_name = collection_name or self.COLLECTION_NAME
        self.connection_string = settings.database_url
        self.embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
            dimensions=settings.embedding_dimensions,
        )
        self._store: PGVector | None = None

    def get_store(self) -> PGVector:
        """Get or create the vector store."""
        if self._store is None:
            self._store = PGVector(
                embeddings=self.embeddings,
                collection_name=self.collection_name,
                connection=self.connection_string,
                use_jsonb=True,
            )
        return self._store

    def index_game_summaries(self, games_df: pd.DataFrame) -> int:
        """Index game summary documents.

        Each game becomes a document with metadata for filtering.
        """
        documents = []
        for _, game in games_df.iterrows():
            content = _build_game_summary_text(game)
            metadata = {
                "doc_type": "game_summary",
                "game_id": str(game.get("game_id", "")),
                "home_team": str(game.get("home_team", "")),
                "away_team": str(game.get("away_team", "")),
                "date": str(game.get("date", "")),
                "season": str(game.get("season", "")),
            }
            documents.append(Document(page_content=content, metadata=metadata))

        if documents:
            store = self.get_store()
            store.add_documents(documents)
            logger.info(f"Indexed {len(documents)} game summaries")

        return len(documents)

    def index_player_seasons(self, player_stats_df: pd.DataFrame) -> int:
        """Index player season summary documents."""
        documents = []
        for _, player in player_stats_df.iterrows():
            content = _build_player_season_text(player)
            metadata = {
                "doc_type": "player_season",
                "player_id": str(player.get("player_id", "")),
                "player_name": str(player.get("player_name", player.get("shooterName", ""))),
                "team": str(player.get("team", "")),
                "season": str(player.get("season", "")),
            }
            documents.append(Document(page_content=content, metadata=metadata))

        if documents:
            store = self.get_store()
            store.add_documents(documents)
            logger.info(f"Indexed {len(documents)} player season documents")

        return len(documents)

    def index_shot_sequences(
        self, shots_df: pd.DataFrame, group_by: str = "game_id"
    ) -> int:
        """Index shot sequences grouped by game."""
        documents = []
        for group_key, group_df in shots_df.groupby(group_by):
            content = _build_shot_sequence_text(group_df)
            metadata = {
                "doc_type": "shot_sequence",
                group_by: str(group_key),
                "n_shots": len(group_df),
                "n_goals": int(group_df["goal"].sum()) if "goal" in group_df.columns else 0,
            }
            documents.append(Document(page_content=content, metadata=metadata))

        if documents:
            store = self.get_store()
            store.add_documents(documents)
            logger.info(f"Indexed {len(documents)} shot sequence documents")

        return len(documents)

    def clear_index(self) -> None:
        """Clear all documents from the index."""
        store = self.get_store()
        store.delete_collection()
        self._store = None
        logger.info(f"Cleared index collection '{self.collection_name}'")


def _build_game_summary_text(game: pd.Series) -> str:
    """Build a text summary of a game for embedding."""
    parts = []
    if "home_team" in game.index and "away_team" in game.index:
        parts.append(f"{game['home_team']} vs {game['away_team']}")
    if "date" in game.index:
        parts.append(f"Date: {game['date']}")
    if "home_score" in game.index and "away_score" in game.index:
        parts.append(f"Final Score: {game['home_score']}-{game['away_score']}")
    if "home_shots" in game.index and "away_shots" in game.index:
        parts.append(f"Shots: {game['home_shots']}-{game['away_shots']}")
    if "home_xg" in game.index and "away_xg" in game.index:
        parts.append(f"xG: {game['home_xg']:.2f}-{game['away_xg']:.2f}")
    return " | ".join(parts)


def _build_player_season_text(player: pd.Series) -> str:
    """Build a text summary of a player's season for embedding."""
    name = player.get("player_name", player.get("shooterName", "Unknown"))
    parts = [f"Player: {name}"]
    if "team" in player.index:
        parts.append(f"Team: {player['team']}")
    if "total_shots" in player.index:
        parts.append(f"Shots: {player['total_shots']}")
    if "total_goals" in player.index:
        parts.append(f"Goals: {player['total_goals']}")
    if "shooting_pct" in player.index:
        parts.append(f"Shooting%: {player['shooting_pct']:.1f}%")
    if "high_danger_pct" in player.index:
        parts.append(f"HD%: {player['high_danger_pct']:.1f}%")
    return " | ".join(parts)


def _build_shot_sequence_text(shots_df: pd.DataFrame) -> str:
    """Build a text summary of shots in a game for embedding."""
    n_shots = len(shots_df)
    n_goals = int(shots_df["goal"].sum()) if "goal" in shots_df.columns else 0
    parts = [f"{n_shots} shots, {n_goals} goals"]
    if "xg" in shots_df.columns:
        parts.append(f"Total xG: {shots_df['xg'].sum():.2f}")
    if "danger_zone" in shots_df.columns:
        hd = (shots_df["danger_zone"] == 2).sum()
        parts.append(f"High danger: {hd}")
    return " | ".join(parts)
