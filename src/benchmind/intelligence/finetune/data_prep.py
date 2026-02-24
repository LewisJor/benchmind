"""Tactical narrative corpus generation for fine-tuning.

Generates instruction-following training data (Alpaca format) from
play-by-play data and SHAP explanations using a teacher model (Claude).

TODO: Implement full corpus generation pipeline:
1. For each NHL game (2019-2025):
   a. Extract all possessions from play-by-play
   b. Compute xG + SHAP for each shot
   c. Generate narrative via Claude API (teacher model)
   d. Include game context, score state, period
2. Quality filter: human review of 500 samples
3. Deduplication and diversity sampling
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from benchmind.config import get_settings


@dataclass
class TrainingExample:
    """A single fine-tuning training example in Alpaca format."""

    instruction: str
    input: str
    output: str

    def to_dict(self) -> dict[str, str]:
        return {
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
        }


def generate_shot_narration_examples(
    shots_with_shap: list[dict[str, Any]],
    output_path: Path | None = None,
) -> list[TrainingExample]:
    """Generate training examples from shots with SHAP explanations.

    Args:
        shots_with_shap: List of dicts with 'shot_features', 'shap_explanation', 'narration'.
        output_path: Optional path to save as JSONL.

    Returns:
        List of TrainingExample objects.

    TODO: Implement teacher model (Claude) narration generation.
    Currently expects pre-generated narrations in the input data.
    """
    examples = []
    for shot in shots_with_shap:
        instruction = "Explain this hockey shot's expected goals prediction in tactical terms."
        input_text = _format_shot_input(shot)
        output_text = shot.get("narration", "")

        if output_text:
            examples.append(TrainingExample(
                instruction=instruction,
                input=input_text,
                output=output_text,
            ))

    logger.info(f"Generated {len(examples)} shot narration training examples")

    if output_path and examples:
        _save_examples(examples, output_path)

    return examples


def generate_game_summary_examples(
    games_with_summaries: list[dict[str, Any]],
    output_path: Path | None = None,
) -> list[TrainingExample]:
    """Generate training examples from game summaries.

    TODO: Implement teacher model game summary generation.
    """
    examples = []
    for game in games_with_summaries:
        instruction = "Provide a tactical summary of this hockey game."
        input_text = _format_game_input(game)
        output_text = game.get("summary", "")

        if output_text:
            examples.append(TrainingExample(
                instruction=instruction,
                input=input_text,
                output=output_text,
            ))

    logger.info(f"Generated {len(examples)} game summary training examples")

    if output_path and examples:
        _save_examples(examples, output_path)

    return examples


def generate_scouting_report_examples(
    players_with_reports: list[dict[str, Any]],
    output_path: Path | None = None,
) -> list[TrainingExample]:
    """Generate training examples from scouting reports.

    TODO: Implement teacher model scouting report generation.
    """
    examples = []
    for player in players_with_reports:
        instruction = "Generate a scouting report for this hockey player."
        input_text = _format_player_input(player)
        output_text = player.get("report", "")

        if output_text:
            examples.append(TrainingExample(
                instruction=instruction,
                input=input_text,
                output=output_text,
            ))

    logger.info(f"Generated {len(examples)} scouting report training examples")

    if output_path and examples:
        _save_examples(examples, output_path)

    return examples


def _format_shot_input(shot: dict[str, Any]) -> str:
    """Format shot data as model input."""
    parts = []
    if "xg" in shot:
        parts.append(f"xG: {shot['xg']:.3f}")
    if "shap_explanation" in shot:
        exp = shot["shap_explanation"]
        parts.append(f"Base value: {exp.get('base_value', 0):.3f}")
        contribs = exp.get("feature_contributions", [])[:5]
        for c in contribs:
            parts.append(f"  {c['feature']}: {c['shap_value']:+.3f} (value: {c['feature_value']:.2f})")
    return "\n".join(parts)


def _format_game_input(game: dict[str, Any]) -> str:
    """Format game data as model input."""
    parts = []
    parts.append(f"{game.get('home_team', '?')} vs {game.get('away_team', '?')}")
    parts.append(f"Score: {game.get('home_score', '?')}-{game.get('away_score', '?')}")
    parts.append(f"Shots: {game.get('home_shots', '?')}-{game.get('away_shots', '?')}")
    return "\n".join(parts)


def _format_player_input(player: dict[str, Any]) -> str:
    """Format player data as model input."""
    parts = [f"Player: {player.get('name', 'Unknown')}"]
    for key in ["goals", "assists", "points", "shooting_pct", "xg_per_60"]:
        if key in player:
            parts.append(f"  {key}: {player[key]}")
    return "\n".join(parts)


def _save_examples(examples: list[TrainingExample], path: Path) -> None:
    """Save training examples as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(example.to_dict()) + "\n")
    logger.info(f"Saved {len(examples)} examples to {path}")
