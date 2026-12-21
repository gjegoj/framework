"""Ranking objectives over ordered columns of scalar scores."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.losses.registry import loss_registry


class RankingLoss(nn.Module, ABC):
    """Compare a matrix of scalar scores [B, N] with optional row supervision."""

    @abstractmethod
    def validate_layout(self, *, num_scores: int | None, target: TargetInfo) -> None:
        """Check the target policy even when the score count is still unknown."""

    def validate_target(self, target: Tensor, info: TargetInfo) -> None:
        """Check encoded values against fitted metadata when the tensor alone is ambiguous."""

    @abstractmethod
    def forward(self, scores: Tensor, target: Tensor | None = None) -> Tensor:
        """Return a scalar mean. Each column has a position in the declared input order."""


@loss_registry.register("ranknet")
class RankNetLoss(RankingLoss):
    """Rank pairs by preference for the first input. Target 1 favors the first, 0 the second.

    The probability of preferring the first input is ``sigmoid(first score - second score)``.
    For ``model.inputs: [left, right]`` and a winner column, use ``classes: [right, left]``.
    """

    def validate_layout(self, *, num_scores: int | None, target: TargetInfo) -> None:
        _validate_pair(num_scores, target, allow_probability=True)

    def validate_target(self, target: Tensor, info: TargetInfo) -> None:
        if info.classes is not None and target.dtype != torch.int64:
            raise DataError("Hard preferences require int64 class indices.")
        if info.classes is None and not target.is_floating_point():
            raise DataError("Probabilities require a floating-point target.")

    def forward(self, scores: Tensor, target: Tensor | None = None) -> Tensor:
        """Compare two scores against a hard index or the probability of preferring column zero."""
        preference = _preference(scores, target)
        with torch.autocast(device_type=scores.device.type, enabled=False):
            first, second = scores.float().unbind(dim=1)
            return F.binary_cross_entropy_with_logits(first - second, preference)


@loss_registry.register("margin_ranking")
class MarginRankingLoss(RankingLoss):
    """Enforce a score margin. Class index 1 favors the first input, 0 the second.

    Args:
        margin (float): Nonnegative minimum gap between the two scores.
    """

    def __init__(self, margin: float = 0.0) -> None:
        super().__init__()
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
            raise ConfigError(f"MarginRankingLoss.margin must be finite and nonnegative, got {margin!r}.")
        self.margin = float(margin)

    def validate_layout(self, *, num_scores: int | None, target: TargetInfo) -> None:
        _validate_pair(num_scores, target, allow_probability=False)

    def validate_target(self, target: Tensor, info: TargetInfo) -> None:
        if target.dtype != torch.int64:
            raise DataError("MarginRankingLoss requires int64 class indices.")

    def forward(self, scores: Tensor, target: Tensor | None = None) -> Tensor:
        """Translate class index 1 to a preference for column zero and index 0 to column one."""
        if not isinstance(target, Tensor) or target.dtype != torch.int64:
            raise DataError("MarginRankingLoss requires int64 class indices.")
        direction = 2 * _preference(scores, target) - 1
        with torch.autocast(device_type=scores.device.type, enabled=False):
            first, second = scores.float().unbind(dim=1)
            return F.margin_ranking_loss(first, second, direction, margin=self.margin)


def _validate_pair(num_scores: int | None, target: TargetInfo, *, allow_probability: bool) -> None:
    if num_scores not in (None, 2):
        raise ConfigError("Pairwise ranking requires two scores per row.")
    if not target.has_target:
        raise ConfigError("Pairwise ranking requires a preference target encoder.")
    if target.classes is not None:
        if target.num_classes != 2 or target.num_outputs is not None:
            raise ConfigError("Expected one class index from exactly two preference classes.")
    elif not allow_probability:
        raise ConfigError("MarginRankingLoss requires hard labels. Use RankNetLoss for probabilistic targets.")
    elif target.num_outputs != 1 or target.value_range != (0.0, 1.0):
        raise ConfigError("RankNetLoss requires a scalar probability with value_range=[0, 1].")


def _preference(scores: Tensor, target: Tensor | None) -> Tensor:
    if not isinstance(scores, Tensor) or not scores.is_floating_point() or scores.ndim != 2 or scores.shape[1] != 2:
        raise DataError("Pairwise ranking requires floating-point scores of shape [B, 2].")
    rows = scores.shape[0]
    if not rows:
        raise DataError("Pairwise ranking requires at least 1 pair.")
    if not isinstance(target, Tensor) or target.device != scores.device:
        raise DataError("Expected a preference target tensor on the same device as the scores.")
    if target.is_floating_point():
        if target.shape not in ((rows,), (rows, 1)):
            raise DataError(f"Expected probability target shape ({rows},) or ({rows}, 1), got {tuple(target.shape)}.")
        return target.reshape(rows).float()
    if target.dtype != torch.int64 or target.shape != (rows,):
        raise DataError(f"Expected an int64 hard preference vector of shape ({rows},).")
    return target.float()
