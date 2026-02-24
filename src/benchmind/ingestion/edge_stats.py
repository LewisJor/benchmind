"""NHL EDGE tracking stats client.

EDGE stats provide skating speed, shot velocity, and other tracking metrics.
Available via the NHL stats API at api.nhle.com.
"""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd
from loguru import logger

from benchmind.config import get_settings


class EdgeStatsClient:
    """Client for NHL EDGE tracking statistics."""

    def __init__(self, timeout: float = 30.0) -> None:
        settings = get_settings()
        self.stats_base_url = settings.nhl_stats_api_base_url.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                headers={"User-Agent": "BenchMind/0.1.0"},
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> EdgeStatsClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _get(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        client = await self._get_client()
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()

    async def get_skater_speed_stats(
        self,
        season: str = "20242025",
        game_type: int = 2,
        limit: int = 100,
        start: int = 0,
    ) -> dict[str, Any]:
        """Get skater skating speed statistics.

        Includes top speed, average speed, distance skated per game.
        """
        url = f"{self.stats_base_url}/skater/summary"
        params = {
            "isAggregate": "false",
            "isGame": "false",
            "sort": '[{"property":"speed","direction":"DESC"}]',
            "start": start,
            "limit": limit,
            "factCayenneExp": "gamesPlayed>=1",
            "cayenneExp": f"gameTypeId={game_type} and seasonId<={season} and seasonId>={season}",
        }
        return await self._get(url, params=params)

    async def get_skater_shot_speed(
        self,
        season: str = "20242025",
        game_type: int = 2,
        limit: int = 100,
        start: int = 0,
    ) -> dict[str, Any]:
        """Get skater shot speed statistics from EDGE tracking."""
        url = f"{self.stats_base_url}/skater/shottype"
        params = {
            "isAggregate": "false",
            "isGame": "false",
            "sort": '[{"property":"shootsCatches","direction":"ASC"}]',
            "start": start,
            "limit": limit,
            "factCayenneExp": "gamesPlayed>=1",
            "cayenneExp": f"gameTypeId={game_type} and seasonId<={season} and seasonId>={season}",
        }
        return await self._get(url, params=params)

    async def get_all_skater_speed_stats(
        self, season: str = "20242025", game_type: int = 2
    ) -> pd.DataFrame:
        """Fetch all skater speed stats, paginating through results."""
        all_data: list[dict[str, Any]] = []
        start = 0
        limit = 100

        while True:
            data = await self.get_skater_speed_stats(
                season=season, game_type=game_type, limit=limit, start=start
            )
            records = data.get("data", [])
            if not records:
                break
            all_data.extend(records)
            total = data.get("total", 0)
            start += limit
            if start >= total:
                break
            logger.debug(f"Fetched {len(all_data)}/{total} skater speed records")

        if not all_data:
            return pd.DataFrame()

        df = pd.DataFrame(all_data)
        logger.info(f"Fetched {len(df)} skater EDGE stats for season {season}")
        return df

    async def get_goalie_stats(
        self,
        season: str = "20242025",
        game_type: int = 2,
        limit: int = 100,
        start: int = 0,
    ) -> dict[str, Any]:
        """Get goalie stats including save percentages by shot type."""
        url = f"{self.stats_base_url}/goalie/summary"
        params = {
            "isAggregate": "false",
            "isGame": "false",
            "sort": '[{"property":"savePct","direction":"DESC"}]',
            "start": start,
            "limit": limit,
            "factCayenneExp": "gamesPlayed>=1",
            "cayenneExp": f"gameTypeId={game_type} and seasonId<={season} and seasonId>={season}",
        }
        return await self._get(url, params=params)
