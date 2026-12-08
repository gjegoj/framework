"""Binary cross-entropy with logits supporting ignore_index, shape alignment, and MixUp soft targets."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.registry import loss_registry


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


def prepare_binary_inputs(
    outputs: Tensor,
    targets: Tensor,
    *,
    ignore_index: int | None,
    context: str,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Align binary logits/targets and return ``(aligned_targets_float, valid_mask | None)``.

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
        target_probs = targets[:, 1:2].to(dtype=outputs.dtype)
        return outputs, target_probs, valid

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

    if ignore_index is not None and not aligned.is_floating_point():
        valid = aligned != ignore_index
        safe_targets = torch.where(valid, aligned, 0).to(dtype=outputs.dtype)
        return outputs, safe_targets, valid
    return outputs, aligned.to(dtype=outputs.dtype), None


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

    def _broadcast_pos_weight(self, outputs: Tensor) -> Tensor | None:
        if self.pos_weight is None:
            return None
        if outputs.ndim <= 2:
            return self.pos_weight
        # Broadcast per-channel pos_weight over spatial dimensions (B, C, H, W).
        return self.pos_weight.view(1, -1, *([1] * (outputs.ndim - 2)))

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute mean binary cross-entropy over valid entries, returning 0 with live grad if all ignored."""
        logits, target_probs, valid = prepare_binary_inputs(
            outputs,
            targets,
            ignore_index=self.ignore_index,
            context="BinaryCrossEntropyLoss",
        )
        pos_weight = self._broadcast_pos_weight(logits)
        if valid is None:
            return F.binary_cross_entropy_with_logits(logits, target_probs, pos_weight=pos_weight)
        if not valid.any():
            return (logits * 0.0).sum()
        element_losses = F.binary_cross_entropy_with_logits(
            logits, target_probs, pos_weight=pos_weight, reduction="none"
        )
        return element_losses[valid].mean()
