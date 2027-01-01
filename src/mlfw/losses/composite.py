"""Weighted composite loss combining multiple named PyTorch loss modules."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from typing import ClassVar

from torch import Tensor, nn

from mlfw.core import ConfigError, ModelError
from mlfw.losses.registry import loss_registry


@loss_registry.register("composite")
class CompositeLoss(nn.Module):
    """Sum of named child loss modules with nonnegative scalar weights.

    Args:
        losses (Mapping[str, nn.Module]): Non-empty mapping of term names to loss modules.
        weights (Mapping[str, float] | None): Optional per-term nonnegative scalar weights (default ``1.0``).
    """

    forwards_task_context: ClassVar[bool] = True

    def __init__(
        self,
        losses: Mapping[str, nn.Module],
        weights: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        if not losses:
            raise ConfigError("CompositeLoss requires at least one child loss.")
        for name, module in losses.items():
            validate_term_name(name)
            if not isinstance(module, nn.Module):
                raise ConfigError(
                    f"CompositeLoss: child '{name}' must be a torch.nn.Module, got {type(module).__name__}.",
                )
        if weights is not None and not isinstance(weights, Mapping):
            raise ConfigError(f"CompositeLoss: weights must be a mapping or None, got {type(weights).__name__}.")
        raw_weights = dict(weights) if weights is not None else {}
        unknown = sorted(set(raw_weights) - set(losses))
        if unknown:
            raise ConfigError(f"CompositeLoss: weights given for unknown loss term(s) {unknown}.")

        self.losses = nn.ModuleDict(losses)
        self.weights: dict[str, float] = {
            name: validate_term_weight(name, raw_weights.get(name, 1.0)) for name in losses
        }
        if not any(weight > 0.0 for weight in self.weights.values()):
            raise ConfigError("CompositeLoss requires at least one term with positive weight.")

    def set_weight(self, term: str, value: float) -> None:
        """Update one named term's nonnegative scalar weight."""
        if term not in self.losses:
            raise ConfigError(f"CompositeLoss: unknown loss term '{term}'. Available terms: {list(self.losses)}.")
        self.weights[term] = validate_term_weight(term, value)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute the weighted sum of all child losses."""
        return self.forward_with_components(outputs, targets)[0]

    def forward_with_components(self, outputs: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute weighted total loss and detached unweighted component tensors (``loss_<name>``)."""
        return sum_weighted_components(
            ((name, module(outputs, targets), self.weights[name]) for name, module in self.losses.items()),
            context="CompositeLoss",
        )


def sum_weighted_components(
    items: Iterable[tuple[str, Tensor, float]],
    *,
    context: str,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Lazily validate scalar component tensors, detach ``loss_<name>`` logs, and return their weighted sum."""
    total: Tensor | None = None
    components: dict[str, Tensor] = {}
    for name, value, weight in items:
        if not isinstance(value, Tensor) or value.ndim != 0:
            actual = f"shape {tuple(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
            raise ModelError(f"{context}: term '{name}' must return a scalar (0D) tensor, got {actual}.")
        components[f"loss_{name}"] = value.detach()
        weighted = value * weight
        total = weighted if total is None else total + weighted
    if total is None:
        raise ConfigError(f"{context} requires at least one component.")
    return total, components


def iter_loss_terms(loss: nn.Module, path: str = "loss") -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(path, module)`` for every leaf loss that receives the head output directly.

    Unwraps ``CompositeLoss`` recursively without descending into opaque custom wrapper modules.
    """
    if isinstance(loss, CompositeLoss):
        for name, child in loss.losses.items():
            yield from iter_loss_terms(child, f"{path}.losses.{name}")
        return
    yield path, loss


def validate_term_name(name: str, *, context: str = "CompositeLoss") -> None:
    """Validate that a loss term or level name is safe for ``nn.ModuleDict`` and log keys."""
    if not isinstance(name, str) or not name or "." in name or hasattr(nn.ModuleDict(), name):
        raise ConfigError(f"{context}: invalid or reserved loss term name {name!r}. Rename it.")


def validate_term_weight(name: str, weight: float, *, context: str = "CompositeLoss") -> float:
    """Validate a finite nonnegative scalar weight and return it as ``float``."""
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0.0:
        raise ConfigError(f"{context}: weight for '{name}' must be a finite nonnegative number, got {weight!r}.")
    return float(weight)
