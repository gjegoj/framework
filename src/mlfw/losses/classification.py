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
        if not 0.0 <= label_smoothing <= 1.0:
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
        if not math.isfinite(gamma) or gamma < 0.0:
            raise ConfigError(f"FocalLoss: gamma must be >= 0.0, got {gamma}.")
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


@loss_registry.register("asymmetric")
class AsymmetricLoss(nn.Module):
    """Asymmetric focusing loss with negative probability shifting for imbalanced binary and multilabel tasks.

    Implements Ridnik et al. (ICCV 2021) using separate focusing exponents for positives and negatives and
    optional hard thresholding (``clip``) on easy negative probabilities.

    Args:
        gamma_neg (float): Negative focusing exponent ``>= 0.0``. Defaults to ``4.0``.
        gamma_pos (float): Positive focusing exponent ``>= 0.0``. Defaults to ``1.0``.
        clip (float): Probability shift/threshold for negative examples in ``[0.0, 1.0)``. Defaults to ``0.05``.
        ignore_index (int | None): Optional integer target value excluded from the loss.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__()
        if not math.isfinite(gamma_neg) or gamma_neg < 0.0:
            raise ConfigError(f"AsymmetricLoss: gamma_neg must be a finite number >= 0.0, got {gamma_neg!r}.")
        if not math.isfinite(gamma_pos) or gamma_pos < 0.0:
            raise ConfigError(f"AsymmetricLoss: gamma_pos must be a finite number >= 0.0, got {gamma_pos!r}.")
        if not 0.0 <= clip < 1.0:
            raise ConfigError(f"AsymmetricLoss: clip must be in [0.0, 1.0), got {clip!r}.")
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.ignore_index = ignore_index

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute asymmetric loss over valid entries, returning 0 with live grad if all ignored."""
        if outputs.dtype in (torch.float16, torch.bfloat16):
            outputs = outputs.float()
        logits, target_probs, valid = _prepare_binary_inputs(
            outputs,
            targets,
            ignore_index=self.ignore_index,
            context="AsymmetricLoss",
        )
        probs = logits.sigmoid()
        pos_weight: Tensor | float = (
            1.0 if self.gamma_pos == 0.0 else (1.0 - probs).clamp_min(_PT_EPS) ** self.gamma_pos
        )
        pos_loss = -target_probs * pos_weight * F.logsigmoid(logits)

        if self.clip == 0.0:
            neg_weight: Tensor | float = 1.0 if self.gamma_neg == 0.0 else probs.clamp_min(_PT_EPS) ** self.gamma_neg
            neg_loss = -(1.0 - target_probs) * neg_weight * F.logsigmoid(-logits)
        else:
            p_m = (probs - self.clip).clamp_min(0.0)
            log_neg = (1.0 - p_m).clamp_min(_PT_EPS).log()
            # Guard 0 * inf = NaN in backward for fractional gamma_neg (0 < gamma_neg < 1) when p_m == 0.
            neg_weight = (
                1.0 if self.gamma_neg == 0.0 else torch.where(p_m > 0.0, p_m.clamp_min(_PT_EPS) ** self.gamma_neg, 0.0)
            )
            neg_loss = -(1.0 - target_probs) * neg_weight * log_neg

        loss = pos_loss + neg_loss
        if valid is None:
            return loss.mean()
        return _masked_mean(loss, valid)


@loss_registry.register("logit_norm")
class LogitNormLoss(nn.Module):
    """Cross-entropy over L2-normalized logits divided by temperature (Wei et al., ICML 2022).

    Reduces overconfidence and improves robustness to label noise by making predictions invariant to
    positive logit scaling while preserving exact zero-row stability under mixed precision.

    Args:
        temperature (float): Positive scaling temperature with finite float32 reciprocal. Defaults to ``0.04``.
        weight (Tensor | None): Optional per-class weight tensor forwarded to ``CrossEntropyLoss``.
        ignore_index (int): Integer class index excluded from the loss. Defaults to ``-100``.
        label_smoothing (float): Label smoothing factor in ``[0.0, 1.0]``. Defaults to ``0.0``.
    """

    def __init__(
        self,
        temperature: float = 0.04,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ConfigError(f"LogitNormLoss: temperature must be a finite positive number, got {temperature!r}.")
        value = float(temperature)
        reciprocal = torch.tensor(1.0 / value, dtype=torch.float32).item()
        if not math.isfinite(reciprocal) or reciprocal <= 0.0:
            raise ConfigError(
                "LogitNormLoss: temperature must have a finite positive float32 reciprocal (1 / temperature), "
                f"got {temperature!r}.",
            )
        self.temperature = value
        self.ignore_index = ignore_index
        self._ce = CrossEntropyLoss(weight=weight, ignore_index=ignore_index, label_smoothing=label_smoothing)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute logit-normalized cross-entropy over 2D ``(B, C)`` or spatial ``(B, C, ...)`` logits."""
        if outputs.ndim < 2 or outputs.shape[1] < 2:
            raise DataError(
                f"LogitNormLoss requires outputs with at least 2 dimensions and 2 channels, "
                f"got shape {tuple(outputs.shape)}.",
            )
        with torch.autocast(device_type=outputs.device.type, enabled=False):
            logits_f32 = outputs.float()
            normalized = F.normalize(logits_f32, dim=1, eps=_PT_EPS)
            nonzero = (logits_f32 != 0).any(dim=1, keepdim=True)
            safe_norm = torch.where(nonzero, normalized, 0.0)
            return self._ce.forward(safe_norm / self.temperature, targets)


@loss_registry.register("logit_adjustment")
class LogitAdjustmentLoss(nn.Module):
    """Cross-entropy with prior-adjusted logits for long-tail multiclass classification (Menon et al., ICLR 2021).

    Adds ``tau * log(priors)`` to the raw logits before computing cross-entropy. Accepts either normalized
    class probabilities or raw positive class counts and normalizes them into the ``log_priors`` buffer.

    Args:
        class_priors (Sequence[float]): Sequence of at least 2 finite strictly positive probabilities or counts.
        tau (float): Adjustment strength ``>= 0.0`` (``0.0`` reduces to standard cross-entropy). Defaults to ``1.0``.
        ignore_index (int): Integer class index excluded from the loss. Defaults to ``-100``.
        label_smoothing (float): Label smoothing factor in ``[0.0, 1.0]``. Defaults to ``0.0``.
    """

    log_priors: Tensor

    def __init__(
        self,
        class_priors: Sequence[float],
        tau: float = 1.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(tau) or tau < 0.0:
            raise ConfigError(f"LogitAdjustmentLoss: tau must be a finite number >= 0.0, got {tau!r}.")
        values = list(class_priors)
        if len(values) < 2:
            raise ConfigError(
                f"LogitAdjustmentLoss: class_priors must contain at least 2 entries, got {len(values)}.",
            )
        for item in values:
            if not math.isfinite(item) or item <= 0.0:
                raise ConfigError(
                    f"LogitAdjustmentLoss: class_priors entries must be finite positive numbers, got {item!r}.",
                )
        raw = torch.tensor([float(value) for value in values], dtype=torch.float32)
        priors = raw / raw.sum()
        self.register_buffer("log_priors", priors.log())
        self.tau = float(tau)
        self.ignore_index = ignore_index
        self.num_classes = len(values)
        self._ce = CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=label_smoothing)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute logit-adjusted cross-entropy over 2D ``(B, C)`` or spatial ``(B, C, ...)`` logits."""
        if outputs.ndim < 2 or outputs.shape[1] != self.num_classes:
            raise DataError(
                f"LogitAdjustmentLoss expected {self.num_classes} channels on dim 1, got shape {tuple(outputs.shape)}.",
            )
        with torch.autocast(device_type=outputs.device.type, enabled=False):
            priors_view = self.log_priors.float().view(1, -1, *([1] * (outputs.ndim - 2)))
            adjusted = outputs.float() + self.tau * priors_view
            return self._ce.forward(adjusted, targets)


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
    if isinstance(pos_weight, (int, float)):
        if not math.isfinite(pos_weight) or pos_weight <= 0.0:
            raise ConfigError(
                f"BinaryCrossEntropyLoss: pos_weight must be a finite positive number, got {pos_weight!r}."
            )
        return torch.tensor([float(pos_weight)], dtype=torch.float32)
    values = list(pos_weight)
    if not values:
        raise ConfigError("BinaryCrossEntropyLoss: pos_weight sequence cannot be empty.")
    for item in values:
        if not math.isfinite(item) or item <= 0.0:
            raise ConfigError(
                f"BinaryCrossEntropyLoss: pos_weight entries must be finite positive numbers, got {item!r}.",
            )
    return torch.tensor([float(value) for value in values], dtype=torch.float32)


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
    if isinstance(alpha, (int, float)):
        if not 0.0 < alpha < 1.0:
            raise ConfigError(f"FocalLoss: scalar alpha must be in (0, 1), got {alpha!r}.")
        return torch.tensor(float(alpha), dtype=torch.float32)
    values = list(alpha)
    if not values:
        raise ConfigError("FocalLoss: alpha sequence cannot be empty.")
    for item in values:
        if not math.isfinite(item) or item < 0.0:
            raise ConfigError(f"FocalLoss: alpha weights must be finite non-negative numbers, got {item!r}.")
    return torch.tensor([float(value) for value in values], dtype=torch.float32)
