"""Contrastive learning from paired views or explicit triplets."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, DataError, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import ContrastiveLoss
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("contrastive")
class ContrastiveTask(Task):
    """Learn embeddings from ordered groups of related images.

    Args:
        target_info (TargetInfo): Task name with ``has_target=False`` for supervision by input order.
        embedding_dim (int): Positive number of channels per embedding.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    loss: ContrastiveLoss | None

    def __init__(self, target_info: TargetInfo, embedding_dim: int, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.has_target:
            raise ConfigError(f"{self.context} does not accept a target_encoder.")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ConfigError(f"{self.context}: embedding_dim must be a positive integer, got {embedding_dim!r}.")
        self.embedding_dim = embedding_dim
        self._num_embeddings: int | None = None
        self._named: bool | None = None

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Bind the embedding count and distinguish named roles from repeated views."""
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(
                f"{self.context}: group_size must be an integer >= 2, got {group_size!r}. "
                "Declare multiple model.inputs or at least two views."
            )
        if not isinstance(named, bool):
            raise ConfigError(f"{self.context}: named must be a boolean, got {named!r}.")
        if self.loss is not None:
            self.loss.validate_layout(num_embeddings=group_size, embedding_dim=self.embedding_dim, named=named)
        self._num_embeddings = group_size
        self._named = named

    @property
    def prediction_info(self) -> TensorInfo:
        """Emit one embedding per image."""
        return TensorInfo(Layout.GLOBAL, self.embedding_dim)

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Pass one batch per group position to the objective in FP32."""
        if self.loss is None:
            raise ConfigError(f"{self.context} requires set_loss() before compute().")
        embeddings = self._require_output(model_output)
        if (
            not embeddings.is_floating_point()
            or embeddings.ndim != 3
            or embeddings.shape[0] != len(batch)
            or embeddings.shape[1] < 2
            or self._num_embeddings not in (None, embeddings.shape[1])
            or embeddings.shape[2] != self.embedding_dim
        ):
            count = self._num_embeddings or "N >= 2"
            raise ModelError(
                f"{self.context} requires floating-point shape [{len(batch)}, {count}, {self.embedding_dim}]."
            )
        if batch.targets:
            raise DataError(f"{self.context}: unexpected targets.")
        if self._num_embeddings is None:
            try:
                self.loss.validate_layout(num_embeddings=embeddings.shape[1], embedding_dim=self.embedding_dim)
            except ConfigError as exc:
                raise ModelError(f"{self.context}: {exc}") from exc
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            return self._evaluate_loss(*embeddings.float().unbind(dim=1))

    def predict(self, output: Tensor) -> Tensor:
        """Preserve magnitude for distance-based retrieval."""
        return output

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Contrastive tasks monitor loss directly."""
        self.validate_metric_view(view)
        return None

    def _validate_loss(self, loss: nn.Module) -> None:
        if not isinstance(loss, ContrastiveLoss):
            raise ConfigError(
                f"{self.context} does not accept {type(loss).__name__}. Use a ContrastiveLoss such as 'triplet_margin'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{self.context}: {type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(
                num_embeddings=self._num_embeddings, embedding_dim=self.embedding_dim, named=self._named
            )
        except ConfigError as exc:
            raise ConfigError(f"{self.context}: {exc}") from exc
