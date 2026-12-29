"""Cross-entropy and focal losses for classification and segmentation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.registry import loss_registry

_FOCAL_MODES = frozenset({"multiclass", "binary", "multilabel"})
_PT_EPS = 1e-7


@loss_registry.register("cross_entropy")
@loss_registry.register("CrossEntropyLoss")
class CrossEntropyLoss(nn.CrossEntropyLoss):
    """Drop-in ``torch.nn.CrossEntropyLoss`` safe for all-ignored targets and MixUp soft targets.

    Fixes two PyTorch edge cases without changing standard behavior:
    - All-ignored integer batches/masks return ``0.0`` with a live gradient graph instead of ``NaN``.
    - Floating-point soft targets filter out zeroed ``ignore_index`` rows (``target.sum(dim=1) > 0``)
      and avoid PyTorch's ``RuntimeError`` when ``ignore_index != -100``.
    """

    def __init__(
        self,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        if (
            isinstance(label_smoothing, bool)
            or not isinstance(label_smoothing, (int, float))
            or not math.isfinite(label_smoothing)
            or not 0.0 <= label_smoothing <= 1.0
        ):
            raise ConfigError(f"CrossEntropyLoss: label_smoothing must be in [0.0, 1.0], got {label_smoothing!r}.")
        super().__init__(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=float(label_smoothing),
        )

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute cross-entropy over valid samples/pixels."""
        if target.is_floating_point():
            valid = target.sum(dim=1) > 0.0
            per_item = F.cross_entropy(
                input,
                target,
                weight=self.weight,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            if self.reduction == "mean":
                return _masked_mean(per_item, valid)
            masked = torch.where(valid, per_item, 0.0)
            return masked.sum() if self.reduction == "sum" else masked

        if self.reduction != "mean":
            return super().forward(input, target)

        loss_sum = F.cross_entropy(
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="sum",
            label_smoothing=self.label_smoothing,
        )
        valid = target != self.ignore_index
        if self.weight is None:
            return loss_sum / valid.sum().clamp_min(1)
        indices = target.long().masked_fill(~valid, 0)
        weight_sum = self.weight.to(dtype=loss_sum.dtype)[indices].masked_fill(~valid, 0.0).sum()
        empty = weight_sum == 0
        return loss_sum.masked_fill(empty, 0.0) / weight_sum.masked_fill(empty, 1.0)


@loss_registry.register("bce")
class BinaryCrossEntropyLoss(nn.Module):
    """BCE with logits supporting ``ignore_index``, ``(B, 1, ...)``/``(B, ...)`` alignment, and MixUp soft targets.

    Args:
        pos_weight (float | Sequence[float] | None): Optional positive-class weight(s).
        ignore_index (int | None): Optional integer target value excluded from the loss.
    """

    pos_weight: Tensor | None

    def __init__(
        self,
        pos_weight: float | Sequence[float] | None = None,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__()
        if ignore_index is not None and (isinstance(ignore_index, bool) or not isinstance(ignore_index, int)):
            raise ConfigError(f"BinaryCrossEntropyLoss: ignore_index must be an int or None, got {ignore_index!r}.")
        self.ignore_index = ignore_index
        self.register_buffer("pos_weight", _parse_pos_weight(pos_weight))

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute mean binary cross-entropy over valid entries, returning 0 with live grad if all ignored."""
        logits, target_probs, valid = _prepare_binary_inputs(
            outputs,
            targets,
            ignore_index=self.ignore_index,
            context="BinaryCrossEntropyLoss",
        )
        pos_weight = self._broadcast_pos_weight(logits)
        if valid is None:
            return F.binary_cross_entropy_with_logits(logits, target_probs, pos_weight=pos_weight)
        element_losses = F.binary_cross_entropy_with_logits(
            logits, target_probs, pos_weight=pos_weight, reduction="none"
        )
        return _masked_mean(element_losses, valid)

    def _broadcast_pos_weight(self, outputs: Tensor) -> Tensor | None:
        if self.pos_weight is None:
            return None
        if outputs.ndim <= 2:
            return self.pos_weight
        # Broadcast per-channel pos_weight over spatial dimensions (B, C, H, W).
        return self.pos_weight.view(1, -1, *([1] * (outputs.ndim - 2)))


@loss_registry.register("focal")
class FocalLoss(nn.Module):
    """Cross-entropy discounted by ``(1 - p_t) ** gamma`` for multiclass, binary, and multilabel tasks.

    Supports both global ``(B, C)`` and spatial ``(B, C, H, W)`` logits, ``ignore_index``, and soft targets
    from MixUp/CutMix/Mosaic. The task injects ``mode`` automatically via ``loss_kwargs`` so multiclass
    uses softmax while binary and multilabel use independent per-channel sigmoid focal loss.

    Args:
        gamma (float): Focusing parameter ``>= 0.0``. Defaults to ``2.0``.
        alpha (float | Sequence[float] | None): Scalar positive weight in ``(0, 1)`` for binary/multilabel
            modes, or per-class/per-label weight sequence for multiclass/multilabel modes.
        ignore_index (int): Integer class index excluded from the loss. Defaults to ``-100``.
        mode (Literal["multiclass", "binary", "multilabel"]): Loss formulation. Defaults to ``"multiclass"``.
    """

    alpha: Tensor | None

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | Sequence[float] | None = None,
        ignore_index: int = -100,
        mode: Literal["multiclass", "binary", "multilabel"] = "multiclass",
    ) -> None:
        super().__init__()
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0.0:
            raise ConfigError(f"FocalLoss: gamma must be >= 0.0, got {gamma}.")
        if mode not in _FOCAL_MODES:
            raise ConfigError(f"FocalLoss: mode must be one of {sorted(_FOCAL_MODES)}, got {mode!r}.")
        parsed_alpha = _parse_alpha(alpha)
        if parsed_alpha is not None:
            if mode == "binary" and parsed_alpha.ndim != 0:
                raise ConfigError("FocalLoss: binary mode requires scalar alpha in (0, 1), not a sequence.")
            if mode == "multiclass" and parsed_alpha.ndim != 1:
                raise ConfigError("FocalLoss: multiclass mode requires a per-class alpha sequence, not a scalar.")
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.mode = mode
        self.register_buffer("alpha", parsed_alpha)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute focal loss over 2D ``(B, C)`` or 4D ``(B, C, H, W)`` logits."""
        if self.mode in {"binary", "multilabel"}:
            return self._forward_sigmoid(outputs, targets)
        if outputs.ndim >= 2 and outputs.shape[1] < 2:
            raise DataError(
                f"FocalLoss in multiclass mode requires at least 2 channels, got shape {tuple(outputs.shape)}; "
                "use mode='binary' for single-logit outputs.",
            )

        if targets.is_floating_point():
            valid = targets.sum(dim=1) > 0.0
            log_probs = F.log_softmax(outputs, dim=1)
            probs = log_probs.exp()
            pt = (targets * probs).sum(dim=1)
            if self.alpha is None:
                weighted = targets
            else:
                alpha_view = self.alpha.view(1, -1, *([1] * (outputs.ndim - 2)))
                weighted = targets * alpha_view
            ce = -(weighted * log_probs).sum(dim=1)
            return _masked_mean(self._focal_weight(pt) * ce, valid)

        ce = F.cross_entropy(
            outputs,
            targets.long(),
            weight=self.alpha,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid = targets != self.ignore_index
        safe_targets = torch.where(valid, targets.long(), 0)
        pt = outputs.softmax(dim=1).gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        return _masked_mean(self._focal_weight(pt) * ce, valid)

    def _focal_weight(self, pt: Tensor) -> Tensor:
        if self.gamma == 0.0:
            return torch.ones_like(pt)
        # Clamp (1 - pt) away from 0 so fractional gamma (0 < gamma < 1) never yields inf * 0 = NaN in backward.
        return (1.0 - pt).clamp_min(_PT_EPS) ** self.gamma

    def _forward_sigmoid(self, outputs: Tensor, targets: Tensor) -> Tensor:
        # Autocast promotes BCE alone. Accumulate both BCE and sigmoid gradients before rounding.
        if outputs.dtype in (torch.float16, torch.bfloat16):
            outputs = outputs.float()
        logits, target_probs, valid = _prepare_binary_inputs(
            outputs,
            targets,
            ignore_index=self.ignore_index,
            context="FocalLoss",
        )
        bce = F.binary_cross_entropy_with_logits(logits, target_probs, reduction="none")
        probs = logits.sigmoid()
        pt = target_probs * probs + (1.0 - target_probs) * (1.0 - probs)
        loss = self._focal_weight(pt) * bce
        if self.alpha is not None:
            if self.alpha.ndim == 0:
                alpha_factor = target_probs * self.alpha + (1.0 - target_probs) * (1.0 - self.alpha)
            else:
                alpha_view = self.alpha.view(1, -1, *([1] * (logits.ndim - 2)))
                alpha_factor = target_probs * alpha_view + (1.0 - target_probs) * (1.0 - alpha_view)
            loss = alpha_factor * loss
        if valid is None:
            return loss.mean()
        return _masked_mean(loss, valid)


def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    """Mean over entries where ``valid`` is True without host-device sync; returns 0 with live grad if none valid."""
    masked = torch.where(valid, values, 0.0)
    denom = valid.sum().clamp_min(1)
    if masked.dtype in (torch.float16, torch.bfloat16):
        return (masked.float().sum() / denom).to(dtype=masked.dtype)
    return masked.sum() / denom


def _parse_pos_weight(pos_weight: float | Sequence[float] | None) -> Tensor | None:
    if pos_weight is None:
        return None
    if isinstance(pos_weight, (int, float)) and not isinstance(pos_weight, bool):
        if not math.isfinite(pos_weight) or pos_weight <= 0.0:
            raise ConfigError(
                f"BinaryCrossEntropyLoss: pos_weight must be a finite positive number, got {pos_weight!r}."
            )
        return torch.tensor([float(pos_weight)], dtype=torch.float32)
    if isinstance(pos_weight, Sequence) and not isinstance(pos_weight, (str, bytes, bytearray)):
        values = list(pos_weight)
        if not values:
            raise ConfigError("BinaryCrossEntropyLoss: pos_weight sequence cannot be empty.")
        for item in values:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item <= 0.0:
                raise ConfigError(
                    f"BinaryCrossEntropyLoss: pos_weight entries must be finite positive numbers, got {item!r}.",
                )
        return torch.tensor([float(value) for value in values], dtype=torch.float32)
    raise ConfigError(
        f"BinaryCrossEntropyLoss: expected float or sequence for pos_weight, got {type(pos_weight).__name__}.",
    )


def _prepare_binary_inputs(
    outputs: Tensor,
    targets: Tensor,
    *,
    ignore_index: int | None,
    context: str,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Align binary targets with logits while preserving which entries contribute to the loss.

    Handles:
    - ``(B, 1)`` logits with MixUp/CutMix/Mosaic soft ``(B, 2)`` float targets (positive share in column 1,
      rows with zero sum treated as ignored);
    - ``(B, 1, ...)`` logits with ``(B, ...)`` hard/float targets (aligned via ``unsqueeze(1)``);
    - ``outputs.shape == targets.shape`` directly (e.g., binary or multilabel).

    Returns:
        tuple[Tensor, Tensor, Tensor | None]: ``(outputs, target_probs, valid_mask)``.
    """
    if (
        outputs.ndim == 2
        and outputs.shape[1] == 1
        and targets.is_floating_point()
        and targets.ndim == 2
        and targets.shape == (outputs.shape[0], 2)
    ):
        valid = targets.sum(dim=1, keepdim=True) > 0.0
        return outputs, targets[:, 1:2], valid

    if (
        outputs.ndim == targets.ndim + 1
        and outputs.shape[1] == 1
        and outputs.shape[0] == targets.shape[0]
        and outputs.shape[2:] == targets.shape[1:]
    ):
        aligned = targets.unsqueeze(1)
    elif outputs.shape == targets.shape:
        aligned = targets
    else:
        raise DataError(
            f"{context}: incompatible logits shape {tuple(outputs.shape)} and targets shape {tuple(targets.shape)}.",
        )

    if aligned.is_floating_point():
        return outputs, aligned, None
    if ignore_index is not None:
        valid = aligned != ignore_index
        safe_targets = torch.where(valid, aligned, 0).to(dtype=outputs.dtype)
        return outputs, safe_targets, valid
    return outputs, aligned.to(dtype=outputs.dtype), None


def _parse_alpha(alpha: float | Sequence[float] | None) -> Tensor | None:
    if alpha is None:
        return None
    if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ConfigError(f"FocalLoss: scalar alpha must be in (0, 1), got {alpha!r}.")
        return torch.tensor(float(alpha), dtype=torch.float32)
    if isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes, bytearray)):
        values = list(alpha)
        if not values:
            raise ConfigError("FocalLoss: alpha sequence cannot be empty.")
        for item in values:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0.0:
                raise ConfigError(f"FocalLoss: alpha weights must be finite non-negative numbers, got {item!r}.")
        return torch.tensor([float(value) for value in values], dtype=torch.float32)
    raise ConfigError(f"FocalLoss: expected float or sequence for alpha, got {type(alpha).__name__}.")
