"""Embedding retrieval and 1:1 verification metrics evaluated over an epoch gallery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch
import torchmetrics
from torch import Tensor
from torchmetrics.utilities.data import dim_zero_cat

from mlfw.core import ConfigError, DataError
from mlfw.metrics.registry import metric_registry

_BLOCK_SIZE = 1024
_DEFAULT_VERIFICATION_THRESHOLDS = 2001


class EmbeddingMetric[T](torchmetrics.Metric, ABC):
    """Accumulate an epoch gallery and compare normalized embeddings in bounded query blocks."""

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
        if predictions.ndim != 2 or predictions.shape[1] == 0 or not predictions.is_floating_point():
            raise DataError(
                f"{type(self).__name__} requires floating-point embeddings (B, D) with D >= 1, "
                f"got {tuple(predictions.shape)} and {predictions.dtype}.",
            )
        if self.embeddings and predictions.shape[1] != self.embeddings[0].shape[1]:
            raise DataError(
                f"{type(self).__name__} expected embedding dimension {self.embeddings[0].shape[1]}, "
                f"got {predictions.shape[1]}.",
            )
        if (
            targets.shape != (len(predictions),)
            or targets.is_floating_point()
            or targets.is_complex()
            or targets.dtype == torch.bool
        ):
            raise DataError(
                f"{type(self).__name__} requires one integer label per embedding, "
                f"got {tuple(targets.shape)} and {targets.dtype} for {len(predictions)} embeddings.",
            )
        self.embeddings.append(predictions.detach())
        self.labels.append(targets.detach().long())

    def compute(self) -> T:
        """Validate and normalize the accumulated gallery, then compute the metric."""
        labels = dim_zero_cat(self.labels)
        num_identities = labels.unique().numel()
        if num_identities < 2:
            raise DataError(
                f"{type(self).__name__} requires at least 2 distinct identities in the gallery, "
                f"got {num_identities} across {len(labels)} sample(s).",
            )
        with torch.autocast(device_type=labels.device.type, enabled=False):
            embeddings = dim_zero_cat(self.embeddings).float()
            norms = embeddings.norm(dim=1, keepdim=True)
            if not (norms.isfinite() & (norms > 0)).all():
                raise DataError(f"{type(self).__name__}: embedding norms cannot be zero, NaN or Inf.")
            return self._compute_from_gallery(embeddings / norms, labels)

    def _require_matching_pairs(self, labels: Tensor) -> None:
        if labels.unique().numel() == len(labels):
            raise DataError(
                f"{type(self).__name__} requires at least one identity to appear twice in the gallery.",
            )

    def _iter_similarity_blocks(self, embeddings: Tensor, labels: Tensor) -> Iterator[tuple[Tensor, Tensor, int]]:
        for offset in range(0, len(labels), _BLOCK_SIZE):
            queries = embeddings[offset : offset + _BLOCK_SIZE]
            yield queries @ embeddings.T, labels[offset : offset + len(queries)], offset

    def _iter_neighbor_similarities(self, embeddings: Tensor, labels: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
        for similarity, block_labels, offset in self._iter_similarity_blocks(embeddings, labels):
            similarity.diagonal(offset=offset).fill_(float("-inf"))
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
            for similarity, block_labels in self._iter_neighbor_similarities(embeddings, labels)
        ]
        return torch.cat(hits).float().mean()


@metric_registry.register("map")
class MeanAveragePrecision(EmbeddingMetric[Tensor]):
    """Mean Average Precision over all gallery queries that have at least one same-identity match."""

    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        self._require_matching_pairs(labels)
        scores = [
            self._block_average_precision(similarity, block_labels, labels)
            for similarity, block_labels in self._iter_neighbor_similarities(embeddings, labels)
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
    """Cosine verification. Monitor val/<task>/<alias>/best_balanced_accuracy in max mode.

    Sweeps ``num_thresholds`` evenly spaced thresholds across ``[-1, 1]`` and reports the lowest threshold maximizing
    ``balanced_accuracy = 0.5 * (TPR + TNR)``. For task ``identity`` and alias ``verify``, the two results
    are ``val/identity/verify/best_balanced_accuracy`` and ``val/identity/verify/threshold``.

    Args:
        num_thresholds (int): Grid resolution across ``[-1, 1]``. Defaults to ``2001``.
    """

    higher_is_better = None

    def __init__(self, num_thresholds: int = _DEFAULT_VERIFICATION_THRESHOLDS) -> None:
        if isinstance(num_thresholds, bool) or not isinstance(num_thresholds, int) or num_thresholds < 2:
            raise ConfigError(f"Verification: 'num_thresholds' must be an integer >= 2, got {num_thresholds!r}.")
        super().__init__()
        self.num_thresholds = num_thresholds

    def _compute_from_gallery(self, embeddings: Tensor, labels: Tensor) -> dict[str, Tensor]:
        self._require_matching_pairs(labels)
        # Center the grid before division to preserve exact boundaries such as 0.5.
        intervals = self.num_thresholds - 1
        thresholds = (2 * torch.arange(self.num_thresholds, device=labels.device) - intervals) / intervals
        positive_hist = torch.zeros_like(thresholds, dtype=torch.long)
        negative_hist = torch.zeros_like(positive_hist)

        for similarity, block_labels, offset in self._iter_similarity_blocks(embeddings, labels):
            buckets = torch.bucketize(similarity, thresholds, right=True, out_int32=True).sub_(1).clamp_(min=0)
            # Discard the last histogram bin reserved for self-pairs.
            buckets.diagonal(offset=offset).fill_(self.num_thresholds)
            all_counts = torch.bincount(buckets.flatten(), minlength=self.num_thresholds + 1)[:-1]
            same_mask = labels == block_labels.unsqueeze(-1)
            same_counts = torch.bincount(buckets[same_mask], minlength=self.num_thresholds + 1)[:-1]
            positive_hist += same_counts
            negative_hist += all_counts - same_counts

        total_positive = positive_hist.sum()
        total_negative = negative_hist.sum()
        true_positive = total_positive - positive_hist.cumsum(0) + positive_hist
        true_negative = negative_hist.cumsum(0) - negative_hist
        # Compare over a common denominator. Rounding each rate separately can break a tie.
        dtype = torch.float32 if labels.device.type == "mps" else torch.float64
        positives, negatives = total_positive.to(dtype), total_negative.to(dtype)
        scores = true_positive * negatives + true_negative * positives
        best_score, best_index = scores.max(dim=0)
        return {
            "best_balanced_accuracy": (best_score / (2 * positives * negatives)).float(),
            "threshold": thresholds.gather(0, best_index),
        }
