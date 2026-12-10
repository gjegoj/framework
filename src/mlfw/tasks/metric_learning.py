"""Open-set and closed-set deep metric learning task producing L2-normalized embeddings."""

from __future__ import annotations

from typing import Any

import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import ArcFaceLoss
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("metric_learning")
class MetricLearningTask(Task):
    """Learn directional embeddings separating identities with trainable loss prototypes.

    Pairs naturally with ``IdentityEncoder`` (``open_set=True``) and ``GroupedSplit`` so held-out
    identities are evaluated via gallery retrieval metrics (``recall_at_k``, ``map``, ``verification``)
    while exported models ship only the backbone and embedding projection.

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``IdentityEncoder`` or ``LabelEncoder``.
        embedding_dim (int): Output embedding dimensionality shared with the head and default ``ArcFaceLoss``.
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``ArcFaceLoss``.
    """

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        embedding_dim: int,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise ConfigError(
                f"MetricLearningTask '{name}': embedding_dim must be a positive integer, got {embedding_dim!r}.",
            )
        self.embedding_dim = embedding_dim
        self.open_set = target_info.open_set
        self.ignore_index = target_info.ignore_index
        self.prediction_info(target_info)
        if loss is None:
            assert target_info.num_classes is not None
            loss = ArcFaceLoss(
                num_classes=target_info.num_classes,
                embedding_dim=self.embedding_dim,
                ignore_index=target_info.ignore_index,
            )
        self.set_loss(loss)

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global target with at least 2 identities and emit ``embedding_dim`` channels."""
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"MetricLearningTask '{self.name}' requires a global target.")
        if target.num_classes is None or target.num_classes < 2:
            raise ConfigError(f"MetricLearningTask '{self.name}' requires TargetInfo with at least 2 identities.")
        return TensorInfo(Layout.GLOBAL, self.embedding_dim)

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Inject ``embedding_dim`` alongside ``num_classes`` and optional ``ignore_index``."""
        return {**super().loss_context(target), "embedding_dim": self.embedding_dim}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute training loss, returning 0 on open-set evaluation splits with unseen identities."""
        embeddings = model_output.outputs[self.name]
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ModelError(
                f"MetricLearningTask '{self.name}' requires embeddings (B, {self.embedding_dim}), "
                f"got {tuple(embeddings.shape)}.",
            )
        # In open-set runs, validation/test identities are unseen during training so training prototypes do not apply.
        if self.open_set and stage is not Stage.TRAIN:
            return TaskResult(loss=(embeddings * 0.0).sum())
        return self._evaluate_loss(embeddings, batch.targets[self.name])

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Skip training gallery updates; return L2-normalized embeddings and valid labels on evaluation."""
        self.validate_metric_view(view)
        if stage is Stage.TRAIN or self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        embeddings = model_output.outputs[self.name]
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ModelError(
                f"MetricLearningTask '{self.name}' requires embeddings (B, {self.embedding_dim}), "
                f"got {tuple(embeddings.shape)}.",
            )
        targets = batch.targets[self.name].long()
        if self.ignore_index is not None:
            valid = targets != self.ignore_index
            if not valid.any():
                return None
            if not valid.all():
                embeddings, targets = embeddings[valid], targets[valid]
        return self.predict(embeddings), targets

    def predict(self, logits: Tensor) -> Tensor:
        """Return unit-length L2-normalized embedding directions (float32-safe for fp16 inputs)."""
        return F.normalize(logits.float(), dim=1).to(dtype=logits.dtype)
