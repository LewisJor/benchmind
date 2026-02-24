"""Async NHL API client.

Endpoints documented at https://github.com/Zmalski/NHL-API-Reference
Primary base: https://api-web.nhle.com/v1
Stats base:   https://api.nhle.com/stats/rest/en
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import httpx
import pandas as pd
from loguru import logger

from benchmind.config import get_settings


class NHLApiClient:
    """Async client for the NHL public API."""

    def __init__(
        self,
        base_url: str | None = None,
        stats_base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.nhl_api_base_url).rstrip("/")
        self.stats_base_url = (stats_base_url or settings.nhl_stats_api_base_url).rstrip("/")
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

    async def __aenter__(self) -> NHLApiClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _get(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        client = await self._get_client()
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()

    # --- Schedule & Games ---

    async def get_schedule(self, game_date: date | None = None) -> dict[str, Any]:
        """Get the schedule for a specific date (defaults to today)."""
        d = game_date or date.today()
        url = f"{self.base_url}/schedule/{d.strftime('%Y-%m-%d')}"
        logger.debug(f"Fetching schedule for {d}")
        return await self._get(url)

    async def get_season_schedule(self, season: str = "20242025") -> dict[str, Any]:
        """Get the full schedule for a season (e.g., '20242025')."""
        url = f"{self.base_url}/schedule/{season}"
        return await self._get(url)

    async def get_game_ids_for_date(self, game_date: date) -> list[int]:
        """Get all game IDs for a specific date."""
        schedule = await self.get_schedule(game_date)
        game_ids: list[int] = []
        for week in schedule.get("gameWeek", []):
            if week.get("date") == game_date.strftime("%Y-%m-%d"):
                for game in week.get("games", []):
                    game_ids.append(game["id"])
        return game_ids

    # --- Play-by-Play ---

    async def get_play_by_play(self, game_id: int) -> dict[str, Any]:
        """Get play-by-play data for a specific game."""
        url = f"{self.base_url}/gamecenter/{game_id}/play-by-play"
        logger.debug(f"Fetching play-by-play for game {game_id}")
        return await self._get(url)

    async def get_game_landing(self, game_id: int) -> dict[str, Any]:
        """Get game landing page data (includes boxscore summary)."""
        url = f"{self.base_url}/gamecenter/{game_id}/landing"
        return await self._get(url)

    async def get_boxscore(self, game_id: int) -> dict[str, Any]:
        """Get boxscore data for a specific game."""
        url = f"{self.base_url}/gamecenter/{game_id}/boxscore"
        return await self._get(url)

    # --- Players ---

    async def get_player(self, player_id: int) -> dict[str, Any]:
        """Get player landing page (bio, current stats, awards)."""
        url = f"{self.base_url}/player/{player_id}/landing"
        return await self._get(url)

    async def get_player_game_log(
        self, player_id: int, season: str = "20242025", game_type: int = 2
    ) -> dict[str, Any]:
        """Get player game log. game_type: 2=regular season, 3=playoffs."""
        url = f"{self.base_url}/player/{player_id}/game-log/{season}/{game_type}"
        return await self._get(url)

    # --- Standings & Teams ---

    async def get_standings(self, game_date: date | None = None) -> dict[str, Any]:
        """Get current standings or standings as of a specific date."""
        url = f"{self.base_url}/standings/{game_date or 'now'}"
        return await self._get(url)

    async def get_team_roster(self, team_abbrev: str, season: str = "20242025") -> dict[str, Any]:
        """Get team roster. team_abbrev e.g. 'TOR', 'EDM'."""
        url = f"{self.base_url}/roster/{team_abbrev}/{season}"
        return await self._get(url)

    # --- Stats API ---

    async def get_skater_stats(
        self,
        season: str = "20242025",
        game_type: int = 2,
        limit: int = 100,
        start: int = 0,
        sort: str = "points",
    ) -> dict[str, Any]:
        """Get skater summary stats from the stats API."""
        url = f"{self.stats_base_url}/skater/summary"
        params = {
            "isAggregate": "false",
            "isGame": "false",
            "sort": f'[{{"property":"{sort}","direction":"DESC"}}]',
            "start": start,
            "limit": limit,
            "factCayenneExp": f"gamesPlayed>=1",
            "cayenneExp": f"gameTypeId={game_type} and seasonId<={season} and seasonId>={season}",
        }
        return await self._get(url, params=params)

    async def get_goalie_stats(
        self,
        season: str = "20242025",
        game_type: int = 2,
        limit: int = 100,
        start: int = 0,
    ) -> dict[str, Any]:
        """Get goalie summary stats from the stats API."""
        url = f"{self.stats_base_url}/goalie/summary"
        params = {
            "isAggregate": "false",
            "isGame": "false",
            "sort": '[{"property":"wins","direction":"DESC"}]',
            "start": start,
            "limit": limit,
            "factCayenneExp": "gamesPlayed>=1",
            "cayenneExp": f"gameTypeId={game_type} and seasonId<={season} and seasonId>={season}",
        }
        return await self._get(url, params=params)

    # --- Convenience: DataFrames ---

    async def get_play_by_play_df(self, game_id: int) -> pd.DataFrame:
        """Get play-by-play as a flattened DataFrame."""
        data = await self.get_play_by_play(game_id)
        plays = data.get("plays", [])
        if not plays:
            return pd.DataFrame()

        rows = []
        for play in plays:
            row: dict[str, Any] = {
                "game_id": game_id,
                "event_id": play.get("eventId"),
                "period": play.get("periodDescriptor", {}).get("number"),
                "period_type": play.get("periodDescriptor", {}).get("periodType"),
                "time_in_period": play.get("timeInPeriod"),
                "time_remaining": play.get("timeRemaining"),
                "event_type": play.get("typeDescKey"),
                "sort_order": play.get("sortOrder"),
            }
            details = play.get("details", {})
            row["x_coord"] = details.get("xCoord")
            row["y_coord"] = details.get("yCoord")
            row["zone_code"] = details.get("zoneCode")
            row["shot_type"] = details.get("shotType")
            row["scoring_player_id"] = details.get("scoringPlayerId")
            row["shooting_player_id"] = details.get("shootingPlayerId")
            row["goalie_in_net_id"] = details.get("goalieInNetId")
            row["away_score"] = details.get("awayScore")
            row["home_score"] = details.get("homeScore")
            row["event_owner_team_id"] = details.get("eventOwnerTeamId")

            situation = play.get("situationCode", "")
            if len(situation) == 4:
                row["away_skaters"] = int(situation[0])
                row["away_goalie_in"] = int(situation[1])
                row["home_skaters"] = int(situation[2])
                row["home_goalie_in"] = int(situation[3])

            rows.append(row)

        df = pd.DataFrame(rows)
        # Parse time_in_period to seconds
        if "time_in_period" in df.columns:
            df["time_in_period_seconds"] = df["time_in_period"].apply(_parse_time_to_seconds)
        return df

    async def get_games_for_date_range(
        self, start_date: date, end_date: date
    ) -> list[dict[str, Any]]:
        """Get all games between two dates."""
        all_games: list[dict[str, Any]] = []
        current = start_date
        while current <= end_date:
            schedule = await self.get_schedule(current)
            for week in schedule.get("gameWeek", []):
                week_date = datetime.strptime(week["date"], "%Y-%m-%d").date()
                if start_date <= week_date <= end_date:
                    all_games.extend(week.get("games", []))
            # Move forward a week to avoid re-fetching
            current = current.replace(day=current.day + 7) if current.day <= 24 else end_date
            if current > end_date:
                break
        return all_games


def _parse_time_to_seconds(time_str: str | None) -> int | None:
    """Parse 'MM:SS' time string to total seconds."""
    if not time_str or not isinstance(time_str, str):
        return None
    parts = time_str.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + int(parts[1])
    return None
