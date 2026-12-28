"""Contrastive learning from paired views or explicit triplets."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, DataError, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import ContrastiveLoss
from mlfw.tasks._export import L2Normalize
from mlfw.tasks.base import MetricInputs, Task, TaskExport, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("contrastive")
class ContrastiveTask(Task):
    """Learn embeddings from ordered groups of related images.

    Args:
        target_info (TargetInfo): Task name with ``has_target=False`` for supervision by input order.
        embedding_dim (int): Positive number of channels per embedding.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("raw", "normalize")
    loss: ContrastiveLoss | None

    def __init__(self, target_info: TargetInfo, embedding_dim: int, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info != TargetInfo(target_info.name, has_target=False):
            raise ConfigError(f"{self._context} does not accept a target_encoder.")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ConfigError(f"{self._context}: embedding_dim must be a positive integer, got {embedding_dim!r}.")
        self.embedding_dim = embedding_dim
        self._num_embeddings: int | None = None
        self._named: bool | None = None

    @property
    def output_info(self) -> TensorInfo:
        """Emit one embedding per image."""
        return TensorInfo(Layout.GLOBAL, self.embedding_dim)

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Pass one batch per group position to the objective in FP32."""
        if self.loss is None:
            raise ConfigError(f"{self._context} requires set_loss() before compute_loss().")
        embeddings = self._require_output(model_output, batch)
        if (
            embeddings.ndim != 3
            or embeddings.shape[1] < 2
            or self._num_embeddings not in (None, embeddings.shape[1])
            or embeddings.shape[2] != self.embedding_dim
        ):
            count = self._num_embeddings or "N >= 2"
            raise ModelError(
                f"{self._context} requires shape [{len(batch)}, {count}, {self.embedding_dim}], "
                f"got {tuple(embeddings.shape)}."
            )
        if self.name in batch.targets:
            raise DataError(f"{self._context}: unexpected target for a task without a target encoder.")
        if self._num_embeddings is None:
            try:
                self.loss.validate_layout(num_embeddings=embeddings.shape[1], embedding_dim=self.embedding_dim)
            except ConfigError as exc:
                raise ModelError(f"{self._context}: {exc}") from exc
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            return self.apply_loss(*embeddings.float().unbind(dim=1))

    def predict(self, output: Tensor) -> Tensor:
        """Preserve magnitude for distance-based retrieval."""
        return output

    def _resolve_export(self, mode: str) -> TaskExport:
        metadata = {"semantics": "embedding"}
        if mode == "normalize":
            return TaskExport(mode=mode, postprocess=L2Normalize(dim=-1), metadata=metadata)
        resolved = super()._resolve_export(mode)
        return TaskExport(mode=resolved.mode, postprocess=resolved.postprocess, metadata=metadata)

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Contrastive tasks monitor loss directly."""
        return None

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Bind the embedding count and distinguish named roles from repeated views."""
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(
                f"{self._context}: group_size must be an integer >= 2, got {group_size!r}. "
                "Declare multiple model.inputs or at least two views."
            )
        if not isinstance(named, bool):
            raise ConfigError(f"{self._context}: named must be a boolean, got {named!r}.")
        if self.loss is not None:
            self.loss.validate_layout(num_embeddings=group_size, embedding_dim=self.embedding_dim, named=named)
        self._num_embeddings = group_size
        self._named = named

    def _validate_loss(self, loss: nn.Module) -> None:
        if not isinstance(loss, ContrastiveLoss):
            raise ConfigError(
                f"{self._context} does not accept {type(loss).__name__}. Use ContrastiveLoss such as 'triplet_margin'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{self._context}: {type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(
                num_embeddings=self._num_embeddings, embedding_dim=self.embedding_dim, named=self._named
            )
        except ConfigError as exc:
            raise ConfigError(f"{self._context}: {exc}") from exc
