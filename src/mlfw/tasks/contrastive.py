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
        weight (float): Nonnegative loss weight. Defaults to 1.
        loss (nn.Module | None): A ContrastiveLoss, optionally installed via set_loss().
    """

    loss: ContrastiveLoss

    def __init__(
        self,
        target_info: TargetInfo,
        embedding_dim: int,
        *,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.has_target:
            raise ConfigError(f"ContrastiveTask '{self.name}' does not accept a target_encoder.")
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise ConfigError(
                f"ContrastiveTask '{self.name}': embedding_dim must be a positive integer, got {embedding_dim!r}."
            )
        self.embedding_dim = embedding_dim
        self._num_embeddings: int | None = None
        self._named: bool | None = None
        if loss is not None:
            self.set_loss(loss)

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Bind the embedding count and distinguish named roles from repeated views."""
        if type(group_size) is not int or group_size < 2:
            raise ConfigError(
                f"ContrastiveTask '{self.name}': group_size must be an integer >= 2, got {group_size!r}. "
                "Declare multiple model.inputs or at least two views."
            )
        if not isinstance(named, bool):
            raise ConfigError(f"ContrastiveTask '{self.name}': named must be a boolean, got {named!r}.")
        if hasattr(self, "loss"):
            self.loss.validate_layout(num_embeddings=group_size, embedding_dim=self.embedding_dim, named=named)
        self._num_embeddings = group_size
        self._named = named

    @property
    def prediction_info(self) -> TensorInfo:
        """Emit one embedding per image."""
        return TensorInfo(Layout.GLOBAL, self.embedding_dim)

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Pass one batch per group position to the objective in FP32."""
        self._require_loss()
        grouped = model_output.outputs.get(self.name)
        if grouped is None:
            raise ModelError(f"Task '{self.name}': missing model output.")
        if (
            not isinstance(grouped, Tensor)
            or not grouped.is_floating_point()
            or grouped.ndim != 3
            or grouped.shape[0] != len(batch)
            or grouped.shape[1] < 2
            or self._num_embeddings not in (None, grouped.shape[1])
            or grouped.shape[2] != self.embedding_dim
        ):
            count = self._num_embeddings or "N >= 2"
            raise ModelError(
                f"Task '{self.name}' requires floating-point shape [{len(batch)}, {count}, {self.embedding_dim}]."
            )
        if batch.targets:
            raise DataError(f"ContrastiveTask '{self.name}': unexpected targets.")
        if self._num_embeddings is None:
            try:
                self.loss.validate_layout(num_embeddings=grouped.shape[1], embedding_dim=self.embedding_dim)
            except ConfigError as exc:
                raise ModelError(f"Task '{self.name}': {exc}") from exc
        with torch.autocast(device_type=grouped.device.type, enabled=False):
            return self._evaluate_loss(*grouped.float().unbind(dim=1))

    def predict(self, logits: Tensor) -> Tensor:
        """Preserve magnitude for distance-based retrieval."""
        return logits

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
                f"ContrastiveTask '{self.name}' does not accept {type(loss).__name__}. "
                "Use a ContrastiveLoss such as 'triplet_margin'."
            )
        if getattr(loss, "reduction", "mean") != "mean":
            raise ConfigError(f"{type(loss).__name__} requires reduction='mean'.")
        try:
            loss.validate_layout(
                num_embeddings=self._num_embeddings, embedding_dim=self.embedding_dim, named=self._named
            )
        except ConfigError as exc:
            raise ConfigError(f"ContrastiveTask '{self.name}': {exc}") from exc
