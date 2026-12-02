"""Multiclass focal loss supporting per-class weights (`alpha`) and soft targets."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError
from mlfw.losses.registry import loss_registry


@loss_registry.register("focal")
class FocalLoss(nn.Module):
    """Cross-entropy discounted by `(1 - p_t) ** gamma`, with optional per-class `alpha` buffer.

    When `alpha` is given, per-sample weighted focal losses are averaged over the valid sample
    count `N` (`mean(alpha_t * (1 - p_t)^gamma * CE)`), rather than normalized by `sum(alpha_t)`
    as `torch.nn.functional.cross_entropy(..., reduction="mean")` does.
    """

    supports_soft_targets = True
    alpha: Tensor | None

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Sequence[float] | None = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ConfigError(f"FocalLoss: gamma must be >= 0.0, got {gamma}.")
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.register_buffer(
            "alpha",
            None if alpha is None else torch.as_tensor(list(alpha), dtype=torch.float),
        )

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        if targets.is_floating_point():
            log_probs = F.log_softmax(outputs, dim=1)
            probs = log_probs.exp()
            pt = (targets * probs).sum(dim=1)
            weighted = targets if self.alpha is None else targets * self.alpha
            ce = -(weighted * log_probs).sum(dim=1)
            return (((1.0 - pt) ** self.gamma) * ce).mean()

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
        return (((1.0 - pt) ** self.gamma) * ce)[valid].mean()
