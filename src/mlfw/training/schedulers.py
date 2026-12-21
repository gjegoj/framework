"""Built-in PyTorch learning rate schedulers."""

from __future__ import annotations

import math

from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from mlfw.core import ConfigError
from mlfw.training.registry import scheduler_registry


def _validate_ratio(name: str, value: float, *, upper_inclusive: bool) -> float:
    bound = "[0.0, 1.0]" if upper_inclusive else "[0.0, 1.0)"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"WarmupCosineLR '{name}' must be a finite float in {bound}, got {value!r}.")
    in_range = 0.0 <= value <= 1.0 if upper_inclusive else 0.0 <= value < 1.0
    if not in_range:
        raise ConfigError(f"WarmupCosineLR '{name}' must be in {bound}, got {value!r}.")
    return float(value)


@scheduler_registry.register("warmup_cosine")
class WarmupCosineLR(LRScheduler):
    """Linear warmup followed by cosine decay with multiplicative floor; choose warmup_iters or warmup_ratio.

    Args:
        optimizer (Optimizer): Optimizer whose parameter groups are scheduled.
        T_max (int): Total scheduler intervals (epochs or optimizer steps), >= 1.
        warmup_iters (int | None): Warmup length in intervals (`0 <= warmup_iters < T_max`).
        warmup_ratio (float | None): Warmup fraction of `T_max` in `[0.0, 1.0)`.
        start_lr_ratio (float): Starting warmup multiplier in `[0.0, 1.0]`.
        min_lr_ratio (float): Final cosine multiplier in `[0.0, 1.0]`.
        last_epoch (int): Index of the last completed interval (default `-1`).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        T_max: int,  # noqa: N803
        *,
        warmup_iters: int | None = None,
        warmup_ratio: float | None = None,
        start_lr_ratio: float = 0.01,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if isinstance(T_max, bool) or not isinstance(T_max, int) or T_max < 1:
            raise ConfigError(f"WarmupCosineLR 'T_max' must be an integer >= 1, got {T_max!r}.")
        if (warmup_iters is None) == (warmup_ratio is None):
            raise ConfigError("WarmupCosineLR requires exactly one of 'warmup_iters' or 'warmup_ratio'.")
        if warmup_iters is not None:
            if isinstance(warmup_iters, bool) or not isinstance(warmup_iters, int) or not 0 <= warmup_iters < T_max:
                raise ConfigError(
                    f"WarmupCosineLR 'warmup_iters' must be an integer in [0, {T_max}), got {warmup_iters!r}."
                )
            resolved_warmup = warmup_iters
        else:
            assert warmup_ratio is not None
            ratio = _validate_ratio("warmup_ratio", warmup_ratio, upper_inclusive=False)
            resolved_warmup = min(round(T_max * ratio), T_max - 1)

        self.T_max = T_max
        self.warmup_iters = resolved_warmup
        self.start_lr_ratio = _validate_ratio("start_lr_ratio", start_lr_ratio, upper_inclusive=True)
        self.min_lr_ratio = _validate_ratio("min_lr_ratio", min_lr_ratio, upper_inclusive=True)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float | Tensor]:
        step = max(self.last_epoch, 0)
        if self.warmup_iters > 0 and step < self.warmup_iters:
            factor = self.start_lr_ratio + (1.0 - self.start_lr_ratio) * (step / self.warmup_iters)
        else:
            progress = min((step - self.warmup_iters) / (self.T_max - self.warmup_iters), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            factor = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return [float(base_lr) * factor for base_lr in self.base_lrs]
