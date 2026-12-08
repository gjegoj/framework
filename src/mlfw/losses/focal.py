"""Multiclass, binary, and multilabel focal loss supporting 2D/4D tensors, alpha, and soft targets."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.binary import prepare_binary_inputs
from mlfw.losses.registry import loss_registry

_FOCAL_MODES = frozenset({"multiclass", "binary", "multilabel"})
_PT_EPS = 1e-7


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


@loss_registry.register("focal")
class FocalLoss(nn.Module):
    """Cross-entropy discounted by ``(1 - p_t) ** gamma`` for multiclass, binary, and multilabel tasks.

    Supports both global ``(B, C)`` and spatial ``(B, C, H, W)`` logits, ``ignore_index``, and soft targets
    from MixUp/CutMix/Mosaic. The task injects ``mode`` automatically via ``loss_context`` so multiclass
    uses softmax while binary and multilabel use independent per-channel sigmoid focal loss.

    Args:
        gamma (float): Focusing parameter ``>= 0.0``. Defaults to ``2.0``.
        alpha (float | Sequence[float] | None): Scalar positive weight in ``(0, 1)`` for binary/multilabel
            modes, or per-class/per-label weight sequence for multiclass/multilabel modes.
        ignore_index (int): Integer class index excluded from the loss. Defaults to ``-100``.
        mode (Literal["multiclass", "binary", "multilabel"]): Loss formulation. Defaults to ``"multiclass"``.
    """

    supports_soft_targets = True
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

    def _focal_weight(self, pt: Tensor) -> Tensor:
        if self.gamma == 0.0:
            return torch.ones_like(pt)
        # Clamp (1 - pt) away from 0 so fractional gamma (0 < gamma < 1) never yields inf * 0 = NaN in backward.
        return (1.0 - pt).clamp_min(_PT_EPS) ** self.gamma

    def _forward_sigmoid(self, outputs: Tensor, targets: Tensor) -> Tensor:
        logits, target_probs, valid = prepare_binary_inputs(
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
        if not valid.any():
            return (logits * 0.0).sum()
        return loss[valid].mean()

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
            if not valid.any():
                return (outputs * 0.0).sum()
            if not valid.all():
                outputs, targets = outputs[valid], targets[valid]
            log_probs = F.log_softmax(outputs, dim=1)
            probs = log_probs.exp()
            pt = (targets * probs).sum(dim=1)
            if self.alpha is None:
                weighted = targets
            else:
                alpha_view = self.alpha.view(1, -1, *([1] * (outputs.ndim - 2)))
                weighted = targets * alpha_view
            ce = -(weighted * log_probs).sum(dim=1)
            return (self._focal_weight(pt) * ce).mean()

        ce = F.cross_entropy(
            outputs,
            targets.long(),
            weight=self.alpha,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid = targets != self.ignore_index
        if not valid.any():
            return (outputs * 0.0).sum()
        safe_targets = torch.where(valid, targets.long(), 0)
        pt = outputs.softmax(dim=1).gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        return (self._focal_weight(pt) * ce)[valid].mean()
