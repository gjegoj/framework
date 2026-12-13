"""Image ranking from ordered groups of scalar scores."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from mlfw.core import (
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import RankingLoss
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("ranking")
class RankingTask(Task):
    """Learn one scalar score per image. Higher scores rank first.

    Args:
        target_info (TargetInfo): Task name and supervision. Use ``has_target=False`` for ordered inputs alone.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    loss: RankingLoss | None

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE or target_info.open_set or target_info.ignore_index is not None:
            raise ConfigError(f"{self.context} requires a global target without open_set or ignore_index.")
        self._num_scores: int | None = None

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Each score needs an explicit position in the ordered image group."""
        if named is not True:
            raise ConfigError(f"{self.context} requires multiple named images in model.inputs.")
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(f"{self.context}: group_size must be an integer >= 2, got {group_size!r}.")
        if self.loss is not None:
            self.loss.validate_layout(num_scores=group_size, target=self.target_info)
        self._num_scores = group_size

    @property
    def prediction_info(self) -> TensorInfo:
        """Require one global score per image."""
        return TensorInfo(Layout.GLOBAL, 1)

    def loss_context(self) -> dict[str, Any]:
        return {}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Pass one score matrix and the original optional supervision to the objective."""
        if self.loss is None:
            raise ConfigError(f"{self.context} requires set_loss() before compute().")
        scores = self._require_output(model_output)
        if (
            not scores.is_floating_point()
            or scores.ndim != 3
            or scores.shape[0] != len(batch)
            or scores.shape[1] < 2
            or self._num_scores not in (None, scores.shape[1])
            or scores.shape[2] != 1
        ):
            count = self._num_scores or "N >= 2"
            raise ModelError(f"{self.context} requires floating-point scores of shape [{len(batch)}, {count}, 1].")
        if self._num_scores is None:
            try:
                self.loss.validate_layout(num_scores=scores.shape[1], target=self.target_info)
            except ConfigError as exc:
                raise ModelError(f"{self.context}: {exc}") from exc
        target = self._require_target(batch) if self.target_info.has_target else None
        if len(batch.targets) != (1 if target is not None else 0):
            raise DataError(f"{self.context}: unexpected targets {list(batch.targets)}.")
        if target is not None:
            if target.ndim == 0 or target.shape[0] != len(batch) or target.device != scores.device:
                raise DataError(f"{self.context}: target must match score batch size and device.")
            self.loss.validate_target(target, self.target_info)
        with torch.autocast(device_type=scores.device.type, enabled=False):
            return self._evaluate_loss(scores.squeeze(-1).float(), target)

    def predict(self, output: Tensor) -> Tensor:
        """Return raw scalar scores ``(B, 1)`` unchanged."""
        return output

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Ranking tasks monitor loss directly and emit no paired metric tensors."""
        self.validate_metric_view(view)
        return None

    def _validate_loss(self, loss: nn.Module) -> None:
        if not isinstance(loss, RankingLoss):
            raise ConfigError(
                f"{self.context} does not accept {type(loss).__name__}. Use a RankingLoss such as 'margin_ranking'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{self.context}: {type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(num_scores=self._num_scores, target=self.target_info)
        except ConfigError as exc:
            raise ConfigError(f"{self.context}: {exc}") from exc
