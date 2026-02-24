"""MoneyPuck CSV downloader and parser.

MoneyPuck provides shot-level data going back to 2007.
Data URL pattern: https://peter-tanner.com/moneypuck/downloads/shots_{season}.csv
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
from loguru import logger

from benchmind.config import get_settings

# MoneyPuck CSV column groups for reference
SHOT_LOCATION_COLS = [
    "arenaAdjustedXCord",
    "arenaAdjustedYCord",
    "xCord",
    "yCord",
    "shotAngle",
    "shotDistance",
    "arenaAdjustedShotDistance",
]
SHOT_TYPE_COLS = ["shotType", "shotRebound", "shotRush"]
GAME_STATE_COLS = [
    "homeSkatersOnIce",
    "awaySkatersOnIce",
    "homeTeamGoals",
    "awayTeamGoals",
    "isPlayoffGame",
]
SHOOTER_COLS = ["shooterPlayerId", "shooterName", "shooterTimeOnIce", "shooterTimeOnIceSinceFaceoff"]
GOALIE_COLS = ["goaliePlayerId", "goalieName"]
TARGET_COL = "goal"


class MoneyPuckClient:
    """Client for downloading and parsing MoneyPuck shot data."""

    # MoneyPuck hosts downloads at peter-tanner.com
    BASE_URL = "https://peter-tanner.com/moneypuck/downloads"

    def __init__(self, data_dir: Path | None = None, timeout: float = 120.0) -> None:
        settings = get_settings()
        self.data_dir = data_dir or settings.raw_data_dir / "moneypuck"
        self.timeout = timeout

    def _csv_url(self, season: str) -> str:
        """Get the CSV download URL for a season (e.g., '2024')."""
        return f"{self.BASE_URL}/shots_{season}.csv"

    async def download_season(self, season: str, force: bool = False) -> Path:
        """Download shot data CSV for a season.

        Args:
            season: Year string, e.g. '2024' for the 2024-25 season.
            force: Re-download even if file exists.

        Returns:
            Path to the downloaded CSV file.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.data_dir / f"shots_{season}.csv"

        if output_path.exists() and not force:
            logger.info(f"MoneyPuck {season} data already exists at {output_path}")
            return output_path

        url = self._csv_url(season)
        logger.info(f"Downloading MoneyPuck {season} shots from {url}")

        async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout)) as client:
            response = await client.get(url, follow_redirects=True)
            response.raise_for_status()

            output_path.write_bytes(response.content)
            logger.info(f"Downloaded {len(response.content) / 1e6:.1f} MB to {output_path}")

        return output_path

    async def download_seasons(
        self, start_season: str = "2015", end_season: str = "2024", force: bool = False
    ) -> list[Path]:
        """Download multiple seasons of shot data."""
        paths = []
        for year in range(int(start_season), int(end_season) + 1):
            path = await self.download_season(str(year), force=force)
            paths.append(path)
        return paths

    def load_season(self, season: str) -> pd.DataFrame:
        """Load a single season's shot data from disk."""
        path = self.data_dir / f"shots_{season}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"MoneyPuck data for {season} not found at {path}. Run download first."
            )
        logger.info(f"Loading MoneyPuck {season} shots from {path}")
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {len(df):,} shots for {season}")
        return df

    def load_seasons(
        self, start_season: str = "2015", end_season: str = "2024"
    ) -> pd.DataFrame:
        """Load and concatenate multiple seasons."""
        frames = []
        for year in range(int(start_season), int(end_season) + 1):
            try:
                df = self.load_season(str(year))
                df["season"] = str(year)
                frames.append(df)
            except FileNotFoundError:
                logger.warning(f"Season {year} not found, skipping")
        if not frames:
            raise FileNotFoundError("No MoneyPuck data found for any requested season")
        combined = pd.concat(frames, ignore_index=True)
        logger.info(f"Loaded {len(combined):,} total shots across {len(frames)} seasons")
        return combined

    @staticmethod
    def clean_shots(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize MoneyPuck shot data.

        - Drop rows with missing coordinates
        - Normalize shot types
        - Add derived columns
        """
        initial_count = len(df)

        # Drop shots with missing coordinates
        df = df.dropna(subset=["xCord", "yCord"])

        # Standardize shot type names
        shot_type_map = {
            "WRIST": "wrist",
            "SLAP": "slap",
            "SNAP": "snap",
            "BACK": "backhand",
            "TIP": "tip",
            "WRAP": "wrap",
            "DEFL": "deflection",
        }
        if "shotType" in df.columns:
            df["shotType"] = df["shotType"].map(shot_type_map).fillna("other")

        # Ensure binary target
        if "goal" in df.columns:
            df["goal"] = df["goal"].astype(int)

        # Compute strength state string
        if "homeSkatersOnIce" in df.columns and "awaySkatersOnIce" in df.columns:
            df["strength_state"] = (
                df["homeSkatersOnIce"].astype(str) + "v" + df["awaySkatersOnIce"].astype(str)
            )

        dropped = initial_count - len(df)
        if dropped > 0:
            logger.info(f"Cleaned shots: dropped {dropped:,} rows with missing data")

        return df.reset_index(drop=True)

    @staticmethod
    def get_shots_summary(df: pd.DataFrame) -> dict[str, float]:
        """Get summary statistics for a shots DataFrame."""
        return {
            "total_shots": len(df),
            "total_goals": int(df["goal"].sum()) if "goal" in df.columns else 0,
            "shooting_pct": float(df["goal"].mean()) if "goal" in df.columns else 0.0,
            "avg_distance": float(df["shotDistance"].mean()) if "shotDistance" in df.columns else 0.0,
            "seasons": df["season"].nunique() if "season" in df.columns else 0,
        }
