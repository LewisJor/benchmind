"""Initial data load into PostgreSQL.

Downloads MoneyPuck data, runs feature engineering, and populates
the database and vector store for development.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmind.config import get_settings


async def seed() -> None:
    """Run the full database seeding pipeline."""
    settings = get_settings()
    logger.info("Starting database seed...")

    # Step 1: Download MoneyPuck data
    logger.info("Step 1: Downloading MoneyPuck shot data...")
    from benchmind.ingestion.moneypuck import MoneyPuckClient

    mp = MoneyPuckClient()
    try:
        await mp.download_season("2024")
        logger.info("MoneyPuck 2024 data downloaded")
    except Exception as e:
        logger.warning(f"MoneyPuck download failed (may need internet): {e}")

    # Step 2: Load and clean data
    logger.info("Step 2: Loading and cleaning data...")
    try:
        shots_df = mp.load_season("2024")
        shots_df = MoneyPuckClient.clean_shots(shots_df)
        logger.info(f"Loaded {len(shots_df):,} cleaned shots")
    except FileNotFoundError:
        logger.error("No MoneyPuck data available. Download data first.")
        return

    # Step 3: Engineer features
    logger.info("Step 3: Engineering features...")
    from benchmind.features.shot_features import engineer_shot_features

    shots_df = engineer_shot_features(shots_df)

    # Step 4: Save processed data
    logger.info("Step 4: Saving processed data...")
    output_path = settings.processed_data_dir / "shots_features.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shots_df.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(shots_df):,} shots to {output_path}")

    # Step 5: Compute player stats
    logger.info("Step 5: Computing player stats...")
    from benchmind.features.player_features import compute_player_season_stats

    player_stats = compute_player_season_stats(shots_df)
    if not player_stats.empty:
        player_path = settings.processed_data_dir / "player_seasons.parquet"
        player_stats.to_parquet(player_path, index=False)
        logger.info(f"Saved {len(player_stats)} player season records")

    # Step 6: Index into pgvector (if database available)
    logger.info("Step 6: Indexing into vector store...")
    try:
        from benchmind.intelligence.rag.indexer import HockeyIndexer

        indexer = HockeyIndexer()
        if not player_stats.empty:
            indexer.index_player_seasons(player_stats)
        logger.info("Vector store indexed")
    except Exception as e:
        logger.warning(f"Vector store indexing skipped: {e}")

    logger.info("Database seed complete!")
    summary = MoneyPuckClient.get_shots_summary(shots_df)
    for key, value in summary.items():
        logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    asyncio.run(seed())
