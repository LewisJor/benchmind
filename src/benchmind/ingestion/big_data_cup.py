"""Stathletes Big Data Cup tracking data parser.

Big Data Cup provides x,y tracking data at the event level
for selected games (typically women's hockey and junior leagues).
Data format includes columns for event coordinates, player positions,
and game context.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

from benchmind.config import get_settings

# Expected columns in Big Data Cup datasets
BDC_COLUMNS = [
    "game_date",
    "Home Team",
    "Away Team",
    "Period",
    "Clock",
    "Home Team Skaters",
    "Away Team Skaters",
    "Home Team Goals",
    "Away Team Goals",
    "Event",
    "X Coordinate",
    "Y Coordinate",
    "X Coordinate 2",
    "Y Coordinate 2",
    "Player",
    "Player 2",
    "Detail 1",
    "Detail 2",
    "Detail 3",
    "Detail 4",
    "Team",
]


class BigDataCupClient:
    """Parser for Stathletes Big Data Cup tracking data."""

    def __init__(self, data_dir: Path | None = None) -> None:
        settings = get_settings()
        self.data_dir = data_dir or settings.raw_data_dir / "big_data_cup"

    def load_dataset(self, filename: str = "BDC_2024.csv") -> pd.DataFrame:
        """Load a Big Data Cup dataset from CSV.

        Args:
            filename: Name of the CSV file in the data directory.

        Returns:
            Cleaned and standardized DataFrame.
        """
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Big Data Cup file not found at {path}")

        df = pd.read_csv(path)
        logger.info(f"Loaded Big Data Cup data: {len(df)} events from {filename}")
        return self._standardize(df)

    def load_all_datasets(self) -> pd.DataFrame:
        """Load and concatenate all Big Data Cup CSV files in the data directory."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Big Data Cup directory not found: {self.data_dir}")

        frames = []
        for path in sorted(self.data_dir.glob("*.csv")):
            df = pd.read_csv(path)
            df["source_file"] = path.name
            frames.append(df)

        if not frames:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        combined = pd.concat(frames, ignore_index=True)
        logger.info(
            f"Loaded {len(combined):,} events from {len(frames)} Big Data Cup files"
        )
        return self._standardize(combined)

    @staticmethod
    def _standardize(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize Big Data Cup column names and types."""
        column_map = {
            "Home Team": "home_team",
            "Away Team": "away_team",
            "Period": "period",
            "Clock": "clock",
            "Home Team Skaters": "home_skaters",
            "Away Team Skaters": "away_skaters",
            "Home Team Goals": "home_goals",
            "Away Team Goals": "away_goals",
            "Event": "event_type",
            "X Coordinate": "x",
            "Y Coordinate": "y",
            "X Coordinate 2": "x2",
            "Y Coordinate 2": "y2",
            "Player": "player",
            "Player 2": "player_2",
            "Detail 1": "detail_1",
            "Detail 2": "detail_2",
            "Detail 3": "detail_3",
            "Detail 4": "detail_4",
            "Team": "team",
        }
        df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

        # Parse clock to seconds
        if "clock" in df.columns:
            df["clock_seconds"] = df["clock"].apply(_parse_clock)

        # Ensure coordinate columns are float
        for col in ["x", "y", "x2", "y2"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def extract_shots(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Extract shot events from tracking data."""
        if df is None:
            df = self.load_all_datasets()
        shots = df[df["event_type"].str.lower().isin(["shot", "goal"])].copy()
        logger.info(f"Extracted {len(shots)} shot events from Big Data Cup data")
        return shots.reset_index(drop=True)

    def extract_passes(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Extract pass events with origin and destination coordinates."""
        if df is None:
            df = self.load_all_datasets()
        passes = df[df["event_type"].str.lower().isin(["play", "incomplete play"])].copy()
        passes["pass_complete"] = passes["event_type"].str.lower() == "play"
        if all(c in passes.columns for c in ["x", "y", "x2", "y2"]):
            passes["pass_distance"] = (
                ((passes["x2"] - passes["x"]) ** 2 + (passes["y2"] - passes["y"]) ** 2) ** 0.5
            )
        logger.info(f"Extracted {len(passes)} pass events from Big Data Cup data")
        return passes.reset_index(drop=True)

    def get_game_list(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Get a summary of all games in the dataset."""
        if df is None:
            df = self.load_all_datasets()
        games = (
            df.groupby(["game_date", "home_team", "away_team"])
            .agg(
                total_events=("event_type", "count"),
                periods=("period", "nunique"),
            )
            .reset_index()
        )
        return games


def _parse_clock(clock_str: str | None) -> int | None:
    """Parse clock string 'MM:SS' to seconds remaining."""
    if not clock_str or not isinstance(clock_str, str):
        return None
    parts = clock_str.split(":")
    if len(parts) == 2:
        try:
            return int(parts[0]) * 60 + int(parts[1])
        except ValueError:
            return None
    return None
