"""Fine-tuned model evaluation scaffold.

TODO: Implement full evaluation pipeline:
- Factual accuracy: 100 hand-labeled Q&A pairs
- Tactical plausibility: Expert review (5-point Likert scale)
- Hallucination rate: Entity verification against NHL API
- ROUGE-L against teacher model outputs
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class EvaluationResult:
    """Results from model evaluation."""

    factual_accuracy: float = 0.0
    hallucination_rate: float = 0.0
    rouge_l: float = 0.0
    plausibility_score: float = 0.0
    n_samples: int = 0
    detailed_results: list[dict[str, Any]] = field(default_factory=list)


def evaluate_factual_accuracy(
    model_outputs: list[str],
    reference_answers: list[str],
    questions: list[str],
) -> float:
    """Evaluate factual accuracy of model outputs against reference.

    TODO: Implement with:
    1. Entity extraction from model outputs (player names, teams, stats)
    2. Verification against NHL API / ground truth database
    3. Compute accuracy as % of outputs with no factual errors

    Args:
        model_outputs: Generated answers from the fine-tuned model.
        reference_answers: Ground truth answers.
        questions: Original questions.

    Returns:
        Factual accuracy score (0-1).
    """
    logger.info(f"Factual accuracy evaluation: {len(model_outputs)} samples")
    raise NotImplementedError(
        "Factual accuracy evaluation requires entity extraction "
        "and NHL API verification. See docstring for implementation guide."
    )


def evaluate_hallucination_rate(
    model_outputs: list[str],
    valid_entities: set[str],
) -> float:
    """Compute hallucination rate by checking entity mentions.

    TODO: Implement:
    1. Extract all entity mentions (player names, team names, stats)
    2. Check each against the valid_entities set
    3. Hallucination rate = invalid_mentions / total_mentions

    Args:
        model_outputs: Generated outputs to evaluate.
        valid_entities: Set of valid entity strings from NHL data.

    Returns:
        Hallucination rate (0-1, lower is better).
    """
    raise NotImplementedError("Hallucination rate evaluation not yet implemented")


def evaluate_rouge_l(
    model_outputs: list[str],
    reference_outputs: list[str],
) -> float:
    """Compute ROUGE-L score against teacher model outputs.

    TODO: Implement using rouge-score package:
    ```python
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = [scorer.score(ref, out)['rougeL'].fmeasure
              for ref, out in zip(reference_outputs, model_outputs)]
    return sum(scores) / len(scores)
    ```
    """
    raise NotImplementedError("ROUGE-L evaluation not yet implemented")


def run_full_evaluation(
    model_path: str,
    eval_data_path: str,
    output_path: str | None = None,
) -> EvaluationResult:
    """Run the complete evaluation suite.

    TODO: Implement full pipeline:
    1. Load fine-tuned model
    2. Generate outputs for all evaluation questions
    3. Run factual accuracy check
    4. Run hallucination detection
    5. Compute ROUGE-L against teacher outputs
    6. Aggregate results

    Args:
        model_path: Path to fine-tuned model (or LoRA adapter).
        eval_data_path: Path to evaluation dataset (JSONL).
        output_path: Optional path to save detailed results.

    Returns:
        EvaluationResult with all metrics.
    """
    logger.info("Full model evaluation scaffold — not yet implemented")
    raise NotImplementedError(
        "Full evaluation requires trained model and evaluation dataset. "
        "See docstring for implementation guide."
    )
