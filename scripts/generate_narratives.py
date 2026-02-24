"""Generate fine-tuning narrative corpus from play-by-play and SHAP data."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from benchmind.config import get_settings


def main() -> None:
    settings = get_settings()
    logger.info("=== Generating Tactical Narrative Corpus ===")

    # Check for required data
    shots_path = settings.processed_data_dir / "shots_features.parquet"
    model_path = settings.models_dir / "xg_model.json"

    if not shots_path.exists():
        logger.error("No processed shots data. Run `make seed` first.")
        return

    if not model_path.exists():
        logger.error("No xG model. Run `make train` first.")
        return

    import pandas as pd

    from benchmind.models.xg.explain import explain_shot
    from benchmind.models.xg.train import load_model

    model = load_model(model_path)
    features_path = settings.models_dir / "feature_names.txt"
    feature_names = features_path.read_text().strip().split("\n")

    df = pd.read_parquet(shots_path)
    logger.info(f"Loaded {len(df):,} shots")

    # Sample shots for narrative generation
    sample_size = min(1000, len(df))
    sample = df.sample(n=sample_size, random_state=42)
    logger.info(f"Sampled {sample_size} shots for narrative generation")

    # Generate SHAP explanations
    available_features = [f for f in feature_names if f in sample.columns]
    explanations = []
    for idx, row in sample.iterrows():
        try:
            exp = explain_shot(model, row[available_features], available_features, top_n=5)
            explanations.append({
                "shot_features": row.to_dict(),
                "shap_explanation": exp,
            })
        except Exception as e:
            logger.debug(f"SHAP failed for shot {idx}: {e}")

    logger.info(f"Generated {len(explanations)} SHAP explanations")

    # Generate narratives using the narrator (requires API key)
    try:
        from benchmind.intelligence.wordalisation.narrator import Narrator

        narrator = Narrator()
        for exp in explanations[:10]:  # Start small
            narration = narrator.narrate_shot(exp["shap_explanation"])
            exp["narration"] = narration
            logger.info(f"xG={exp['shap_explanation']['xg']:.3f}: {narration[:100]}...")
    except Exception as e:
        logger.warning(f"LLM narration skipped (needs API key): {e}")

    # Save as training data
    from benchmind.intelligence.finetune.data_prep import generate_shot_narration_examples

    output_path = settings.processed_data_dir / "tactical_narratives.jsonl"
    examples = generate_shot_narration_examples(explanations, output_path=output_path)
    logger.info(f"Saved {len(examples)} training examples to {output_path}")


if __name__ == "__main__":
    main()
