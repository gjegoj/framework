"""Cross-entropy loss handling all-ignored batches and MixUp/CutMix soft targets with custom ignore_index."""

from __future__ import annotations

import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.losses.registry import loss_registry


@loss_registry.register("cross_entropy")
@loss_registry.register("CrossEntropyLoss")
class CrossEntropyLoss(nn.CrossEntropyLoss):
    """Drop-in ``torch.nn.CrossEntropyLoss`` safe for all-ignored targets and MixUp soft targets.

    Fixes two PyTorch edge cases without changing standard behavior:
    - All-ignored integer batches/masks return ``0.0`` with a live gradient graph instead of ``NaN``.
    - Floating-point soft targets filter out zeroed ``ignore_index`` rows (``target.sum(dim=1) > 0``)
      and avoid PyTorch's ``RuntimeError`` when ``ignore_index != -100``.
    """

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute cross-entropy over valid samples/pixels."""
        if target.is_floating_point():
            valid = target.sum(dim=1) > 0.0
            if not valid.any():
                return (input * 0.0).sum()
            if not valid.all():
                input, target = input[valid], target[valid]
            return F.cross_entropy(
                input,
                target,
                weight=self.weight,
                reduction=self.reduction,
                label_smoothing=self.label_smoothing,
            )

        if not (target != self.ignore_index).any():
            return (input * 0.0).sum()
        return super().forward(input, target)
