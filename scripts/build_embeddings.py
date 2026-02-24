"""Train Action2Vec and Player2Vec embedding models."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmind.config import get_settings


async def main() -> None:
    settings = get_settings()
    logger.info("=== Building Embeddings ===")

    # Step 1: Build possession sequences from play-by-play data
    logger.info("Step 1: Loading play-by-play data...")
    pbp_dir = settings.raw_data_dir / "nhl_api" / "play_by_play"

    if not pbp_dir.exists() or not list(pbp_dir.glob("*.json")):
        logger.warning("No play-by-play data found. Run `make seed` first.")
        logger.info("Alternatively, run the ingestion pipeline to fetch PBP data.")
        return

    import json

    import pandas as pd

    from benchmind.ingestion.nhl_api import NHLApiClient

    # Load all PBP files
    all_pbp = []
    for pbp_file in sorted(pbp_dir.glob("*.json")):
        data = json.loads(pbp_file.read_text())
        game_id = int(pbp_file.stem)
        client = NHLApiClient()
        # Convert to DataFrame format
        plays = data.get("plays", [])
        for play in plays:
            play["game_id"] = game_id
        all_pbp.extend(plays)

    if not all_pbp:
        logger.warning("No play-by-play events found")
        return

    pbp_df = pd.DataFrame(all_pbp)
    logger.info(f"Loaded {len(pbp_df):,} events from {len(list(pbp_dir.glob('*.json')))} games")

    # Step 2: Build possession sequences
    logger.info("Step 2: Building possession sequences...")
    from benchmind.features.possession_features import build_game_sequences

    sequences = build_game_sequences(pbp_df)
    logger.info(f"Built {len(sequences):,} possession sequences")

    # Step 3: Train Action2Vec
    logger.info("Step 3: Training Action2Vec...")
    from benchmind.models.embeddings.action2vec import Action2Vec

    a2v = Action2Vec()
    a2v.train(sequences)
    a2v.save()
    logger.info(f"Action2Vec trained: {a2v.vocab_size} tokens")

    # Step 4: Build player sequences for Player2Vec
    logger.info("Step 4: Building player sequences...")
    # Group sequences by player (requires player mapping from PBP)
    # For now, skip Player2Vec if player data isn't available
    logger.info("Player2Vec requires player-level sequence mapping (not yet implemented)")

    logger.info("Embedding training complete!")


if __name__ == "__main__":
    asyncio.run(main())
