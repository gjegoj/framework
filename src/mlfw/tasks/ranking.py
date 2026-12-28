"""Image ranking from ordered groups of scalar scores."""

from __future__ import annotations

from typing import Any, ClassVar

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
from mlfw.tasks.base import MetricInputs, Task, TaskExport, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("ranking")
class RankingTask(Task):
    """Learn one scalar score per image. Higher scores rank first.

    Args:
        target_info (TargetInfo): Task name and supervision. Use ``has_target=False`` for ordered inputs alone.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("raw",)
    loss: RankingLoss | None

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE or target_info.open_set or target_info.ignore_index is not None:
            raise ConfigError(f"{self._context} requires a global target without open_set or ignore_index.")
        self._num_scores: int | None = None

    @property
    def output_info(self) -> TensorInfo:
        """Require one global score per image."""
        return TensorInfo(Layout.GLOBAL, 1)

    def loss_kwargs(self) -> dict[str, Any]:
        return {}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Pass one score matrix and the original optional supervision to the objective."""
        if self.loss is None:
            raise ConfigError(f"{self._context} requires set_loss() before compute_loss().")
        scores = self._require_output(model_output, batch)
        if (
            scores.ndim != 3
            or scores.shape[1] < 2
            or self._num_scores not in (None, scores.shape[1])
            or scores.shape[2] != 1
        ):
            count = self._num_scores or "N >= 2"
            raise ModelError(
                f"{self._context} requires scores of shape [{len(batch)}, {count}, 1], got {tuple(scores.shape)}."
            )
        if self._num_scores is None:
            try:
                self.loss.validate_layout(num_scores=scores.shape[1], target=self.target_info)
            except ConfigError as exc:
                raise ModelError(f"{self._context}: {exc}") from exc
        target = self._require_target(batch) if self.target_info.has_target else None
        if target is not None:
            if target.device != scores.device:
                raise DataError(f"{self._context}: target must be on {scores.device}, got {target.device}.")
            self.loss.validate_target(target, self.target_info)
        elif self.name in batch.targets:
            raise DataError(f"{self._context}: unexpected target for a task without a target encoder.")
        with torch.autocast(device_type=scores.device.type, enabled=False):
            return self.apply_loss(scores.squeeze(-1).float(), target)

    def predict(self, output: Tensor) -> Tensor:
        """Return per-image scores of shape (B, 1) or (B, N, 1) for a group of N images."""
        return output

    def _resolve_export(self, mode: str) -> TaskExport:
        resolved = super()._resolve_export(mode)
        return TaskExport(mode=resolved.mode, postprocess=resolved.postprocess, metadata={"semantics": "score"})

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Ranking tasks monitor loss directly and emit no paired metric tensors."""
        return None

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Each score needs an explicit position in the ordered image group."""
        if named is not True:
            raise ConfigError(f"{self._context} requires multiple named images in model.inputs.")
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(f"{self._context}: group_size must be an integer >= 2, got {group_size!r}.")
        if self.loss is not None:
            self.loss.validate_layout(num_scores=group_size, target=self.target_info)
        self._num_scores = group_size

    def _validate_loss(self, loss: nn.Module) -> None:
        if not isinstance(loss, RankingLoss):
            raise ConfigError(
                f"{self._context} does not accept {type(loss).__name__}. Use a RankingLoss such as 'margin_ranking'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{self._context}: {type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(num_scores=self._num_scores, target=self.target_info)
        except ConfigError as exc:
            raise ConfigError(f"{self._context}: {exc}") from exc
