"""Embedding retrieval and 1:1 verification metrics evaluated over an epoch gallery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch
import torch.nn.functional as F  # noqa: N812
import torchmetrics
from torch import Tensor
from torchmetrics.utilities.data import dim_zero_cat

from mlfw.core import ConfigError, DataError
from mlfw.metrics.registry import metric_registry

_BLOCK_SIZE = 1024
_DEFAULT_VERIFICATION_THRESHOLDS = 2001


class EmbeddingMetric[T](torchmetrics.Metric, ABC):
    """Base TorchMetrics class accumulating epoch embeddings and labels for gallery evaluation.

    Computes cosine similarities in memory-bounded blocks (avoiding full ``N x N`` matrices) and
    shares accumulated state across sibling metrics inside a ``MetricCollection`` via compute groups.
    """

    higher_is_better: bool | None = True
    full_state_update = False

    embeddings: list[Tensor]
    labels: list[Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.add_state("embeddings", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")

    def update(self, predictions: Tensor, targets: Tensor) -> None:
        """Append one batch of embeddings ``(B, D)`` and integer identity labels ``(B,)``."""
        if predictions.ndim != 2 or targets.ndim != 1 or predictions.shape[0] != targets.shape[0]:
            raise DataError(
                f"{type(self).__name__} requires 2D embeddings (B, D) and 1D labels (B,), "
                f"got {tuple(predictions.shape)} and {tuple(targets.shape)}.",
            )
        self.embeddings.append(predictions.detach())
        self.labels.append(targets.detach().long())

    def compute(self) -> T:
        """Validate and normalize the accumulated gallery, then compute the metric."""
        embeddings = dim_zero_cat(self.embeddings)
        labels = dim_zero_cat(self.labels)
        self._validate_gallery(embeddings, labels)
        normalized = F.normalize(embeddings.float(), dim=1)
        return self._compute_from_gallery(normalized, labels)

    def _validate_gallery(self, embeddings: Tensor, labels: Tensor) -> None:
        non_finite = int((~embeddings.isfinite().all(dim=1)).sum())
        if non_finite:
            raise DataError(
                f"{type(self).__name__}: {non_finite} of {len(embeddings)} embeddings contain NaN or Inf values.",
            )
        if int(labels.unique().numel()) < 2:
            raise DataError(
                f"{type(self).__name__} requires at least 2 distinct identities in the gallery, "
                f"got {len(labels)} sample(s) of a single identity.",
            )

    def _require_matching_pairs(self, labels: Tensor) -> None:
        max_count = int(labels.unique(return_counts=True)[1].max())
        if max_count < 2:
            raise DataError(
                f"{type(self).__name__} requires at least one identity to appear twice in the gallery.",
            )

    def _iter_similarity_blocks(self, embeddings: Tensor, labels: Tensor) -> Iterator[tuple[Tensor, Tensor, int]]:
        for offset in range(0, len(labels), _BLOCK_SIZE):
            queries = embeddings[offset : offset + _BLOCK_SIZE]
            yield queries @ embeddings.T, labels[offset : offset + len(queries)], offset

    def _iter_ranked_blocks(self, embeddings: Tensor, labels: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
        for similarity, block_labels, offset in self._iter_similarity_blocks(embeddings, labels):
            rows = torch.arange(len(block_labels), device=similarity.device)
            similarity[rows, rows + offset] = float("-inf")
            yield similarity, block_labels

    @abstractmethod
    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> T:
        """Compute the metric over L2-normalized gallery ``embeddings`` and ``labels``."""


@metric_registry.register("recall_at_k")
class RecallAtK(EmbeddingMetric[Tensor]):
    """Share of gallery queries with at least one same-identity neighbor in the top-``k`` results.

    Args:
        k (int): Number of nearest neighbors considered. Defaults to ``1``.
    """

    def __init__(self, k: int = 1) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ConfigError(f"RecallAtK: 'k' must be a positive integer, got {k!r}.")
        super().__init__()
        self.k = k

    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        if len(labels) <= self.k:
            raise DataError(
                f"RecallAtK(k={self.k}) requires more than {self.k} gallery samples, got {len(labels)}.",
            )
        hits = [
            (labels[similarity.topk(self.k, dim=-1).indices] == block_labels.unsqueeze(-1)).any(dim=-1)
            for similarity, block_labels in self._iter_ranked_blocks(embeddings, labels)
        ]
        return torch.cat(hits).float().mean()


@metric_registry.register("map")
class MeanAveragePrecision(EmbeddingMetric[Tensor]):
    """Mean Average Precision over all gallery queries that have at least one same-identity match."""

    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        self._require_matching_pairs(labels)
        scores = [
            self._block_average_precision(similarity, block_labels, labels)
            for similarity, block_labels in self._iter_ranked_blocks(embeddings, labels)
        ]
        return torch.cat(scores).mean()

    @staticmethod
    def _block_average_precision(similarity: Tensor, block_labels: Tensor, gallery_labels: Tensor) -> Tensor:
        # Self-similarity is -inf so it always sorts last; slice it off before computing precision@rank.
        order = similarity.argsort(dim=-1, descending=True)[:, :-1]
        matches = (gallery_labels[order] == block_labels.unsqueeze(-1)).float()
        cumulative_hits = matches.cumsum(dim=-1)
        ranks = torch.arange(1, matches.size(-1) + 1, device=matches.device, dtype=matches.dtype)
        precision_at_rank = cumulative_hits / ranks
        total_matches = matches.sum(dim=-1)
        avg_precision = (precision_at_rank * matches).sum(dim=-1) / total_matches.clamp(min=1.0)
        return avg_precision[total_matches > 0]


@metric_registry.register("verification")
class Verification(EmbeddingMetric[dict[str, Tensor]]):
    """1:1 cosine-threshold verification returning ``best_balanced_accuracy`` and best ``threshold`` in one sweep.

    Sweeps ``num_thresholds`` evenly spaced thresholds across ``[-1, 1]`` (plus one sentinel above ``1.0``
    so collapsed identical embeddings cannot beat random chance) and reports the lowest threshold maximizing
    ``balanced_accuracy = 0.5 * (TPR + TNR)``.

    Args:
        num_thresholds (int): Grid resolution across ``[-1, 1]``. Defaults to ``2001``.
    """

    def __init__(self, num_thresholds: int = _DEFAULT_VERIFICATION_THRESHOLDS) -> None:
        if isinstance(num_thresholds, bool) or not isinstance(num_thresholds, int) or num_thresholds < 2:
            raise ConfigError(f"Verification: 'num_thresholds' must be an integer >= 2, got {num_thresholds!r}.")
        super().__init__()
        self.num_thresholds = num_thresholds

    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> dict[str, Tensor]:
        self._require_matching_pairs(labels)
        candidates = self.num_thresholds + 1
        step = 2.0 / (self.num_thresholds - 1)
        thresholds = torch.linspace(-1.0, 1.0 + step, candidates, device=labels.device)
        positive_hist = torch.zeros(candidates, dtype=torch.long, device=labels.device)
        negative_hist = torch.zeros_like(positive_hist)

        for similarity, block_labels, offset in self._iter_similarity_blocks(embeddings, labels):
            buckets = torch.bucketize(similarity, thresholds, right=True, out_int32=True).sub_(1).clamp_(min=0)
            rows = torch.arange(len(block_labels), device=buckets.device)
            # Exclude self-pairs by sending diagonal entries to the sentinel bucket past `candidates`.
            buckets[rows, rows + offset] = candidates
            all_counts = torch.bincount(buckets.flatten(), minlength=candidates + 1)[:candidates]
            same_mask = labels == block_labels.unsqueeze(-1)
            same_counts = torch.bincount(buckets[same_mask], minlength=candidates + 1)[:candidates]
            positive_hist += same_counts
            negative_hist += all_counts - same_counts

        total_positive = positive_hist.sum()
        total_negative = negative_hist.sum()
        true_positive = total_positive - positive_hist.cumsum(0) + positive_hist
        true_negative = negative_hist.cumsum(0) - negative_hist
        tpr = true_positive.float() / total_positive.float()
        tnr = true_negative.float() / total_negative.float()
        balanced_accuracy = 0.5 * (tpr + tnr)
        best_index = int((balanced_accuracy == balanced_accuracy.max()).nonzero()[0])
        return {
            "best_balanced_accuracy": balanced_accuracy[best_index],
            "threshold": thresholds[best_index],
        }
