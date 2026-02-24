"""Data ingestion pipeline orchestrator.

Coordinates the full ingestion pipeline:
1. Fetch previous day's games from NHL API
2. Download updated MoneyPuck CSVs
3. Pull EDGE stats for completed games
4. Run feature engineering
5. Update feature store
6. Update pgvector embeddings
7. Trigger drift check
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from loguru import logger

from benchmind.config import get_settings
from benchmind.ingestion.edge_stats import EdgeStatsClient
from benchmind.ingestion.moneypuck import MoneyPuckClient
from benchmind.ingestion.nhl_api import NHLApiClient


@dataclass
class IngestionResult:
    """Result of an ingestion pipeline run."""

    date: date
    games_fetched: int = 0
    play_by_play_fetched: int = 0
    moneypuck_downloaded: bool = False
    edge_stats_fetched: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


class IngestionOrchestrator:
    """Orchestrates the full data ingestion pipeline."""

    def __init__(
        self,
        nhl_client: NHLApiClient | None = None,
        moneypuck_client: MoneyPuckClient | None = None,
        edge_client: EdgeStatsClient | None = None,
    ) -> None:
        self.nhl_client = nhl_client or NHLApiClient()
        self.moneypuck_client = moneypuck_client or MoneyPuckClient()
        self.edge_client = edge_client or EdgeStatsClient()
        self.settings = get_settings()

    async def run_daily_pipeline(
        self, target_date: date | None = None
    ) -> IngestionResult:
        """Run the daily ingestion pipeline for a specific date.

        Typically triggered at 6 AM ET to process previous day's games.
        """
        target = target_date or (date.today() - timedelta(days=1))
        result = IngestionResult(date=target)
        logger.info(f"Starting daily ingestion pipeline for {target}")

        # Step 1: Fetch game IDs from NHL API
        try:
            game_ids = await self.nhl_client.get_game_ids_for_date(target)
            result.games_fetched = len(game_ids)
            logger.info(f"Found {len(game_ids)} games for {target}")
        except Exception as e:
            result.errors.append(f"Failed to fetch schedule: {e}")
            logger.error(f"Schedule fetch failed: {e}")
            return result

        # Step 2: Fetch play-by-play for each game
        pbp_tasks = [self._fetch_game_pbp(game_id) for game_id in game_ids]
        pbp_results = await asyncio.gather(*pbp_tasks, return_exceptions=True)
        for game_id, pbp_result in zip(game_ids, pbp_results):
            if isinstance(pbp_result, Exception):
                result.errors.append(f"PBP fetch failed for game {game_id}: {pbp_result}")
            else:
                result.play_by_play_fetched += 1

        # Step 3: Download latest MoneyPuck data
        try:
            current_season = _get_current_season_year(target)
            await self.moneypuck_client.download_season(current_season, force=True)
            result.moneypuck_downloaded = True
        except Exception as e:
            result.errors.append(f"MoneyPuck download failed: {e}")
            logger.error(f"MoneyPuck download failed: {e}")

        # Step 4: Fetch EDGE stats
        try:
            edge_df = await self.edge_client.get_all_skater_speed_stats()
            result.edge_stats_fetched = len(edge_df)
        except Exception as e:
            result.errors.append(f"EDGE stats fetch failed: {e}")
            logger.error(f"EDGE stats fetch failed: {e}")

        logger.info(
            f"Daily pipeline complete for {target}: "
            f"{result.games_fetched} games, "
            f"{result.play_by_play_fetched} PBP fetched, "
            f"{len(result.errors)} errors"
        )
        return result

    async def run_historical_backfill(
        self,
        start_date: date,
        end_date: date,
        moneypuck_seasons: list[str] | None = None,
    ) -> list[IngestionResult]:
        """Run historical backfill for a date range.

        Used for initial data population.
        """
        logger.info(f"Starting historical backfill from {start_date} to {end_date}")

        # Download MoneyPuck historical data
        if moneypuck_seasons:
            for season in moneypuck_seasons:
                try:
                    await self.moneypuck_client.download_season(season)
                except Exception as e:
                    logger.error(f"MoneyPuck {season} download failed: {e}")

        # Process day by day
        results = []
        current = start_date
        while current <= end_date:
            result = await self.run_daily_pipeline(current)
            results.append(result)
            current += timedelta(days=1)

        total_games = sum(r.games_fetched for r in results)
        total_errors = sum(len(r.errors) for r in results)
        logger.info(
            f"Historical backfill complete: {total_games} games across "
            f"{len(results)} days, {total_errors} total errors"
        )
        return results

    async def _fetch_game_pbp(self, game_id: int) -> dict[str, Any]:
        """Fetch and store play-by-play for a single game."""
        logger.debug(f"Fetching PBP for game {game_id}")
        pbp = await self.nhl_client.get_play_by_play(game_id)

        # Save raw JSON to data directory
        output_dir = self.settings.raw_data_dir / "nhl_api" / "play_by_play"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{game_id}.json"

        import json

        output_path.write_text(json.dumps(pbp, indent=2))
        logger.debug(f"Saved PBP for game {game_id} to {output_path}")
        return pbp

    async def close(self) -> None:
        """Close all client connections."""
        await self.nhl_client.close()
        await self.edge_client.close()


def _get_current_season_year(d: date) -> str:
    """Get the MoneyPuck season year for a date.

    The NHL season starts in October, so Oct 2024 → season '2024'.
    """
    if d.month >= 10:
        return str(d.year)
    return str(d.year - 1)
