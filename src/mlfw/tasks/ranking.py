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
        weight (float): Nonnegative task loss weight. Defaults to 1.
        loss (nn.Module | None): A RankingLoss, optionally installed via set_loss().
    """

    loss: RankingLoss

    def __init__(
        self,
        target_info: TargetInfo,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE or target_info.open_set or target_info.ignore_index is not None:
            raise ConfigError(f"RankingTask '{self.name}' requires a global target without open_set or ignore_index.")
        self._num_scores: int | None = None
        if loss is not None:
            self.set_loss(loss)

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Each score needs an explicit position in the ordered image group."""
        if named is not True:
            raise ConfigError(f"RankingTask '{self.name}' requires multiple named images in model.inputs.")
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(f"RankingTask '{self.name}': group_size must be an integer >= 2, got {group_size!r}.")
        if hasattr(self, "loss"):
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
        self._require_loss()
        grouped = model_output.outputs.get(self.name)
        if (
            not isinstance(grouped, Tensor)
            or not grouped.is_floating_point()
            or grouped.ndim != 3
            or grouped.shape[0] != len(batch)
            or grouped.shape[1] < 2
            or self._num_scores not in (None, grouped.shape[1])
            or grouped.shape[2] != 1
        ):
            count = self._num_scores or "N >= 2"
            raise ModelError(f"Task '{self.name}' requires floating-point scores of shape [{len(batch)}, {count}, 1].")
        if self._num_scores is None:
            try:
                self.loss.validate_layout(num_scores=grouped.shape[1], target=self.target_info)
            except ConfigError as exc:
                raise ModelError(f"Task '{self.name}': {exc}") from exc
        target = batch.targets.get(self.name)
        if self.target_info.has_target and not isinstance(target, Tensor):
            raise DataError(f"RankingTask '{self.name}': missing target '{self.name}' in batch.")
        if len(batch.targets) != (1 if self.target_info.has_target else 0):
            raise DataError(f"RankingTask '{self.name}': unexpected targets {list(batch.targets)}.")
        if target is not None:
            if target.ndim == 0 or target.shape[0] != len(batch) or target.device != grouped.device:
                raise DataError(f"RankingTask '{self.name}': target must match score batch size and device.")
            self.loss.validate_target(target, self.target_info)
        with torch.autocast(device_type=grouped.device.type, enabled=False):
            return self._evaluate_loss(grouped.squeeze(-1).float(), target)

    def predict(self, logits: Tensor) -> Tensor:
        """Return raw scalar scores ``(B, 1)`` unchanged."""
        return logits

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
                f"RankingTask '{self.name}' does not accept {type(loss).__name__}. "
                "Use a RankingLoss such as 'margin_ranking'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(num_scores=self._num_scores, target=self.target_info)
        except ConfigError as exc:
            raise ConfigError(f"RankingTask '{self.name}': {exc}") from exc
