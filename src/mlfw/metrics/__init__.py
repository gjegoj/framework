"""Metrics package: TorchMetrics fallback registry and embedding retrieval metrics."""

from mlfw.metrics.registry import metric_registry
from mlfw.metrics.retrieval import EmbeddingMetric, MeanAveragePrecision, RecallAtK, Verification

__all__ = [
    "EmbeddingMetric",
    "MeanAveragePrecision",
    "RecallAtK",
    "Verification",
    "metric_registry",
]
