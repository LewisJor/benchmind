"""Natural Stat Trick data parser.

Natural Stat Trick provides advanced team and player metrics via CSV export.
Data is typically downloaded manually or via scheduled scraping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from benchmind.config import get_settings


class NaturalStatTrickClient:
    """Parser for Natural Stat Trick CSV exports."""

    def __init__(self, data_dir: Path | None = None) -> None:
        settings = get_settings()
        self.data_dir = data_dir or settings.raw_data_dir / "natural_stat_trick"

    def load_team_stats(self, season: str, situation: str = "5v5") -> pd.DataFrame:
        """Load team-level stats from CSV export.

        Args:
            season: Season identifier (e.g., '2024').
            situation: Game situation filter ('5v5', 'all', 'pp', 'pk').

        Returns:
            DataFrame with team-level advanced metrics.
        """
        filename = f"team_stats_{season}_{situation}.csv"
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"NST team stats not found at {path}")

        df = pd.read_csv(path)
        logger.info(f"Loaded NST team stats: {len(df)} teams for {season} ({situation})")
        return self._standardize_team_columns(df)

    def load_player_stats(
        self, season: str, position: str = "skaters", situation: str = "5v5"
    ) -> pd.DataFrame:
        """Load player-level stats from CSV export.

        Args:
            season: Season identifier.
            position: 'skaters' or 'goalies'.
            situation: Game situation filter.

        Returns:
            DataFrame with player-level advanced metrics.
        """
        filename = f"player_stats_{season}_{position}_{situation}.csv"
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"NST player stats not found at {path}")

        df = pd.read_csv(path)
        logger.info(f"Loaded NST player stats: {len(df)} players for {season}")
        return self._standardize_player_columns(df)

    def load_line_stats(self, season: str, line_type: str = "forward") -> pd.DataFrame:
        """Load line combination stats.

        Args:
            season: Season identifier.
            line_type: 'forward' (3-player) or 'pair' (2-player defense).
        """
        filename = f"line_stats_{season}_{line_type}.csv"
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"NST line stats not found at {path}")

        df = pd.read_csv(path)
        logger.info(f"Loaded NST line stats: {len(df)} combinations")
        return df

    @staticmethod
    def _standardize_team_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize team stats column names."""
        column_map: dict[str, str] = {
            "Team": "team",
            "GP": "games_played",
            "TOI": "toi_minutes",
            "CF": "corsi_for",
            "CA": "corsi_against",
            "CF%": "corsi_for_pct",
            "FF": "fenwick_for",
            "FA": "fenwick_against",
            "FF%": "fenwick_for_pct",
            "SF": "shots_for",
            "SA": "shots_against",
            "SF%": "shots_for_pct",
            "GF": "goals_for",
            "GA": "goals_against",
            "GF%": "goals_for_pct",
            "xGF": "expected_goals_for",
            "xGA": "expected_goals_against",
            "xGF%": "expected_goals_for_pct",
            "SCF": "scoring_chances_for",
            "SCA": "scoring_chances_against",
            "SCF%": "scoring_chances_for_pct",
            "HDCF": "high_danger_chances_for",
            "HDCA": "high_danger_chances_against",
            "HDCF%": "high_danger_chances_for_pct",
        }
        return df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

    @staticmethod
    def _standardize_player_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize player stats column names."""
        column_map: dict[str, str] = {
            "Player": "player_name",
            "Team": "team",
            "Position": "position",
            "GP": "games_played",
            "TOI": "toi_minutes",
            "Goals": "goals",
            "Total Assists": "assists",
            "First Assists": "first_assists",
            "Total Points": "points",
            "CF": "corsi_for",
            "CA": "corsi_against",
            "CF%": "corsi_for_pct",
            "iCF": "individual_corsi_for",
            "iFF": "individual_fenwick_for",
            "iSCF": "individual_scoring_chances",
            "iHDCF": "individual_high_danger_chances",
            "ixG": "individual_expected_goals",
        }
        return df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

    def get_available_files(self) -> list[dict[str, Any]]:
        """List all available NST data files."""
        if not self.data_dir.exists():
            return []
        files = []
        for path in sorted(self.data_dir.glob("*.csv")):
            files.append({
                "filename": path.name,
                "size_mb": path.stat().st_size / 1e6,
                "path": str(path),
            })
        return files
