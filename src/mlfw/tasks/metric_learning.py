"""Open-set and closed-set deep metric learning task producing L2-normalized embeddings."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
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
from mlfw.losses import ArcFaceLoss
from mlfw.tasks._export import L2Normalize
from mlfw.tasks.base import MetricInputs, Task, TaskExport, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("metric_learning")
class MetricLearningTask(Task):
    """Learn directional embeddings separating identities with trainable loss prototypes.

    Pairs naturally with ``IdentityEncoder`` (``open_set=True``) and ``GroupSplit`` so held-out
    identities are evaluated via gallery retrieval metrics (``recall_at_k``, ``map``, ``verification``)
    while exported models ship only the backbone and embedding projection. A descriptor without labels
    needs only the embedding dimension and can learn from a teacher without identity prototypes.

    Args:
        target_info (TargetInfo): Target metadata from ``IdentityEncoder`` or ``LabelEncoder``.
        embedding_dim (int): Output embedding dimensionality shared with the head and default ``ArcFaceLoss``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("normalize", "raw")

    def __init__(self, target_info: TargetInfo, embedding_dim: int, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ConfigError(
                f"{self._context}: embedding_dim must be a positive integer, got {embedding_dim!r}.",
            )
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self._context} requires a global target.")
        if (target_info.has_target or target_info.classes is not None) and (target_info.num_classes or 0) < 2:
            raise ConfigError(f"{self._context} requires a target_encoder with at least 2 identities.")
        if target_info.num_outputs is not None:
            raise ConfigError(f"{self._context} requires one identity index per sample.")
        self.embedding_dim = embedding_dim

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, self.embedding_dim)

    def _require_identities(self) -> int:
        if not self.target_info.has_target or self.target_info.num_classes is None:
            raise ConfigError(f"{self._context} requires identity labels for loss and metrics.")
        return self.target_info.num_classes

    def _validate_loss(self, loss: nn.Module) -> None:
        self._require_identities()
        super()._validate_loss(loss)

    def validate_metric_view(self, view: str | None) -> None:
        self._require_identities()
        super().validate_metric_view(view)

    def default_loss(self) -> nn.Module:
        return ArcFaceLoss(
            num_classes=self._require_identities(),
            embedding_dim=self.embedding_dim,
            ignore_index=self.target_info.ignore_index,
        )

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``embedding_dim`` alongside ``num_classes`` and optional ``ignore_index``."""
        return {**super().loss_kwargs(), "embedding_dim": self.embedding_dim}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute training loss, returning 0 on open-set evaluation splits with unseen identities."""
        embeddings, target = self._prepare_batch(model_output, batch)
        # Training prototypes do not cover unseen identities.
        if self.target_info.open_set and stage is not Stage.TRAIN:
            return self.zero_loss(embeddings)
        return self.apply_loss(embeddings, target)

    def predict(self, output: Tensor) -> Tensor:
        """Return unit-length L2-normalized embedding directions (float32-safe for fp16 inputs)."""
        return F.normalize(output.float(), dim=1).to(dtype=output.dtype)

    def _resolve_export(self, mode: str) -> TaskExport:
        metadata = {"semantics": "embedding"}
        if mode == "normalize":
            return TaskExport(mode=mode, postprocess=L2Normalize(dim=-1), metadata=metadata)
        resolved = super()._resolve_export(mode)
        return TaskExport(mode=resolved.mode, postprocess=resolved.postprocess, metadata=metadata)

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Skip training gallery updates; return L2-normalized embeddings and valid labels on evaluation."""
        del view
        if stage is Stage.TRAIN:
            return None
        embeddings, target = self._prepare_batch(model_output, batch)
        row_indices: Tensor | None = None
        if self.target_info.ignore_index is not None:
            valid_indices = (target != self.target_info.ignore_index).nonzero(as_tuple=False).squeeze(1)
            if valid_indices.numel() == 0:
                return None
            row_indices = valid_indices if valid_indices.numel() < len(batch) else None
            embeddings, target = embeddings[valid_indices], target[valid_indices]
        return MetricInputs(self.predict(embeddings), target, row_indices=row_indices)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        embeddings = self._require_output(model_output, batch)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ModelError(
                f"{self._context} requires embeddings (B, {self.embedding_dim}), got {tuple(embeddings.shape)}."
            )
        target = self._require_target(batch)
        if target.ndim != 1 or target.is_floating_point() or target.is_complex() or target.dtype == torch.bool:
            raise DataError(
                f"{self._context} requires integer IDs (B,), got {tuple(target.shape)} with dtype {target.dtype}."
            )
        return embeddings, target.long()
