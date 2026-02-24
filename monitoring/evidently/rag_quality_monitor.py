"""RAG retrieval quality monitoring.

Monitors retrieval relevance scores and answer quality over time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from loguru import logger


@dataclass
class RetrievalMetrics:
    """Metrics for a single retrieval event."""

    query: str
    n_documents: int
    avg_similarity: float
    min_similarity: float
    max_similarity: float
    intent: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))


class RAGQualityMonitor:
    """Monitor RAG pipeline retrieval quality.

    Tracks similarity scores, query intent distribution,
    and flags low-confidence retrievals.
    """

    def __init__(self, min_similarity_threshold: float = 0.3) -> None:
        self.min_similarity_threshold = min_similarity_threshold
        self._metrics_buffer: list[RetrievalMetrics] = []

    def record_retrieval(
        self,
        query: str,
        similarity_scores: list[float],
        intent: str,
    ) -> RetrievalMetrics:
        """Record a retrieval event and check quality.

        Args:
            query: The user query.
            similarity_scores: Cosine similarity scores from retrieval.
            intent: Classified query intent.

        Returns:
            RetrievalMetrics for this event.
        """
        if not similarity_scores:
            logger.warning(f"No documents retrieved for query: {query[:50]}")
            metrics = RetrievalMetrics(
                query=query,
                n_documents=0,
                avg_similarity=0.0,
                min_similarity=0.0,
                max_similarity=0.0,
                intent=intent,
            )
            self._metrics_buffer.append(metrics)
            return metrics

        metrics = RetrievalMetrics(
            query=query,
            n_documents=len(similarity_scores),
            avg_similarity=sum(similarity_scores) / len(similarity_scores),
            min_similarity=min(similarity_scores),
            max_similarity=max(similarity_scores),
            intent=intent,
        )

        if metrics.max_similarity < self.min_similarity_threshold:
            logger.warning(
                f"Low retrieval quality for query: {query[:50]}... "
                f"(max_sim={metrics.max_similarity:.3f})"
            )

        self._metrics_buffer.append(metrics)
        return metrics

    def get_summary(self) -> dict:
        """Get summary statistics from the metrics buffer."""
        if not self._metrics_buffer:
            return {"n_queries": 0}

        avg_similarities = [m.avg_similarity for m in self._metrics_buffer]
        low_quality = [
            m
            for m in self._metrics_buffer
            if m.max_similarity < self.min_similarity_threshold
        ]

        intent_counts: dict[str, int] = {}
        for m in self._metrics_buffer:
            intent_counts[m.intent] = intent_counts.get(m.intent, 0) + 1

        return {
            "n_queries": len(self._metrics_buffer),
            "avg_similarity_mean": sum(avg_similarities) / len(avg_similarities),
            "low_quality_rate": len(low_quality) / len(self._metrics_buffer),
            "intent_distribution": intent_counts,
        }

    def flush(self) -> list[RetrievalMetrics]:
        """Flush and return the metrics buffer."""
        metrics = list(self._metrics_buffer)
        self._metrics_buffer.clear()
        return metrics
