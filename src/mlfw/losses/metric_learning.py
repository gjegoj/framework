"""Angular-margin losses (ArcFace with trainable prototypes and CosineArcFace over CosineHead outputs)."""

from __future__ import annotations

import math
from typing import ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.registry import loss_registry

_COSINE_LIMIT = 1.0 - 1e-7


@loss_registry.register("cosine_arcface")
class CosineArcFaceLoss(nn.Module):
    """ArcFace angular-margin cross-entropy over pre-computed cosines (for ``CosineHead``).

    Holds no trainable parameters; class prototypes live in the model head and ship with the model.

    Args:
        margin (float): Angular margin in radians in ``[0, pi)``. Defaults to ``0.5``.
        scale (float): Logit temperature multiplier ``> 0``. Defaults to ``64.0``.
        ignore_index (int | None): Optional integer target index excluded from the loss.
    """

    requires_cosines: ClassVar[bool] = True
    requires_hard_targets: ClassVar[bool] = True

    def __init__(
        self,
        margin: float = 0.5,
        scale: float = 64.0,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__()
        self.margin = _validate_margin(margin, context="CosineArcFaceLoss")
        self.scale = _validate_scale(scale, context="CosineArcFaceLoss")
        if ignore_index is not None and (isinstance(ignore_index, bool) or not isinstance(ignore_index, int)):
            raise ConfigError(f"CosineArcFaceLoss: ignore_index must be an int or None, got {ignore_index!r}.")
        self.ignore_index = ignore_index

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Apply angular margin penalty to cosine similarities ``(B, C)`` and compute cross-entropy."""
        return _angular_margin_loss(
            outputs,
            targets,
            margin=self.margin,
            scale=self.scale,
            ignore_index=self.ignore_index,
            context="CosineArcFaceLoss",
        )


@loss_registry.register("arcface")
class ArcFaceLoss(nn.Module):
    """ArcFace angular-margin loss owning trainable class prototypes ``(num_classes, embedding_dim)``.

    Prototypes are trained alongside the model and saved in checkpoints, while model export ships only
    the backbone and embedding head without training identities.

    Args:
        num_classes (int): Number of training identities (injected via ``loss_kwargs``).
        embedding_dim (int): Embedding width matching the task head output (injected via ``loss_kwargs``).
        margin (float): Angular margin in radians in ``[0, pi)``. Defaults to ``0.5``.
        scale (float): Logit temperature multiplier ``> 0``. Defaults to ``64.0``.
        ignore_index (int | None): Optional integer target index excluded from the loss.
    """

    requires_hard_targets: ClassVar[bool] = True

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        margin: float = 0.5,
        scale: float = 64.0,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = _validate_positive_int(num_classes, name="num_classes", context="ArcFaceLoss", min_value=2)
        self.embedding_dim = _validate_positive_int(embedding_dim, name="embedding_dim", context="ArcFaceLoss")
        self.margin = _validate_margin(margin, context="ArcFaceLoss")
        self.scale = _validate_scale(scale, context="ArcFaceLoss")
        if ignore_index is not None and (isinstance(ignore_index, bool) or not isinstance(ignore_index, int)):
            raise ConfigError(f"ArcFaceLoss: ignore_index must be an int or None, got {ignore_index!r}.")
        self.ignore_index = ignore_index

        self.prototypes = nn.Parameter(torch.empty(self.num_classes, self.embedding_dim))
        nn.init.xavier_uniform_(self.prototypes)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Normalize embeddings and prototypes, compute cosine similarities, and apply ArcFace margin."""
        if outputs.ndim != 2 or outputs.shape[1] != self.embedding_dim:
            raise DataError(
                f"ArcFaceLoss requires 2D embeddings (B, {self.embedding_dim}), got {tuple(outputs.shape)}.",
            )
        with torch.autocast(device_type=outputs.device.type, enabled=False):
            cosines = F.normalize(outputs.float(), dim=1) @ F.normalize(self.prototypes.float(), dim=-1).T
        return _angular_margin_loss(
            cosines,
            targets,
            margin=self.margin,
            scale=self.scale,
            ignore_index=self.ignore_index,
            context="ArcFaceLoss",
        )


def _validate_margin(margin: float, *, context: str) -> float:
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin):
        raise ConfigError(f"{context}: margin must be a finite number in [0, pi), got {margin!r}.")
    if not 0.0 <= margin < math.pi:
        raise ConfigError(f"{context}: margin must be in [0, pi), got {margin!r}.")
    return float(margin)


def _validate_scale(scale: float, *, context: str) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0.0:
        raise ConfigError(f"{context}: scale must be a finite positive number, got {scale!r}.")
    return float(scale)


def _validate_positive_int(value: int, *, name: str, context: str, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ConfigError(f"{context}: '{name}' must be an integer >= {min_value}, got {value!r}.")
    return value


def _angular_margin_loss(
    cosines: Tensor,
    targets: Tensor,
    *,
    margin: float,
    scale: float,
    ignore_index: int | None,
    context: str,
) -> Tensor:
    if targets.is_floating_point() or targets.ndim != 1:
        raise DataError(
            f"{context} requires 1D integer class indices, got shape {tuple(targets.shape)} and dtype {targets.dtype}. "
            "Angular margin is undefined for soft targets from MixUp/CutMix/Mosaic.",
        )
    if cosines.ndim != 2 or cosines.shape[0] != targets.shape[0] or cosines.shape[1] < 2:
        raise DataError(
            f"{context} requires 2D cosines (B, C>=2) matching targets (B,), "
            f"got {tuple(cosines.shape)} and {tuple(targets.shape)}.",
        )

    labels = targets.long()
    valid: Tensor | None = None
    safe_labels = labels
    if ignore_index is not None:
        valid = labels != ignore_index
        safe_labels = torch.where(valid, labels, 0)

    # Run angle math in float32 with autocast disabled: in fp16/bf16 (1 - 1e-7) rounds to 1.0,
    # making d/dx arccos(x) infinite and producing NaN gradients on converged samples.
    with torch.autocast(device_type=cosines.device.type, enabled=False):
        cosines_f32 = cosines.float()
        rows = torch.arange(len(labels), device=cosines_f32.device)
        target_cos = cosines_f32[rows, safe_labels]
        angles = target_cos.clamp(-_COSINE_LIMIT, _COSINE_LIMIT).arccos()
        # Beyond pi - margin, cos(theta + margin) rises again; continue linearly from -1 with slope +1 in cos(theta)
        # so the penalty stays continuous and strictly monotonic across the entire [0, pi) margin range.
        pushed = torch.where(
            angles + margin < math.pi,
            (angles + margin).cos(),
            target_cos + math.cos(margin) - 1.0,
        )
        penalized = cosines_f32.clone()
        penalized[rows, safe_labels] = pushed
        if valid is None:
            return F.cross_entropy(penalized * scale, labels)
        assert ignore_index is not None
        loss_sum = F.cross_entropy(penalized * scale, labels, ignore_index=ignore_index, reduction="sum")
        return loss_sum / valid.sum().clamp_min(1)
