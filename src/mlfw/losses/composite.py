"""Weighted composite loss combining multiple named PyTorch loss modules."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

from torch import Tensor, nn

from mlfw.core import ConfigError, ModelError
from mlfw.losses.registry import loss_registry


@loss_registry.register("composite")
class CompositeLoss(nn.Module):
    """Sum of named child loss modules with positive scalar weights.

    Args:
        losses (Mapping[str, nn.Module]): Non-empty mapping of term names to loss modules.
        weights (Mapping[str, float] | None): Optional per-term positive scalar weights (default ``1.0``).
    """

    def __init__(
        self,
        losses: Mapping[str, nn.Module],
        weights: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        if not losses:
            raise ConfigError("CompositeLoss requires at least one child loss.")
        for name, module in losses.items():
            _validate_term_name(name)
            if not isinstance(module, nn.Module):
                raise ConfigError(
                    f"CompositeLoss: child '{name}' must be a torch.nn.Module, got {type(module).__name__}.",
                )
        raw_weights = dict(weights or {})
        unknown = sorted(set(raw_weights) - set(losses))
        if unknown:
            raise ConfigError(f"CompositeLoss: weights given for unknown loss term(s) {unknown}.")

        self.losses = nn.ModuleDict(losses)
        self.weights: dict[str, float] = {name: _validate_weight(name, raw_weights.get(name, 1.0)) for name in losses}
        if not any(weight > 0.0 for weight in self.weights.values()):
            raise ConfigError("CompositeLoss requires at least one term with positive weight.")

    def set_weight(self, term: str, value: float) -> None:
        """Update one named term's nonnegative scalar weight."""
        if term not in self.losses:
            raise ConfigError(f"CompositeLoss: unknown loss term '{term}'. Available terms: {list(self.losses)}.")
        self.weights[term] = _validate_weight(term, value)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute the weighted sum of all child losses."""
        return self.forward_with_components(outputs, targets)[0]

    def forward_with_components(self, outputs: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute weighted total loss and detached unweighted component tensors (``loss_<name>``)."""
        total: Tensor | None = None
        components: dict[str, Tensor] = {}
        for name, module in self.losses.items():
            value = module(outputs, targets)
            if not isinstance(value, Tensor) or value.ndim != 0:
                actual = f"shape {tuple(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
                raise ModelError(
                    f"CompositeLoss: term '{name}' must return a scalar (0D) tensor, got {actual}.",
                )
            components[f"loss_{name}"] = value.detach()
            weighted = value * self.weights[name]
            total = weighted if total is None else total + weighted
        assert total is not None
        return total, components


def iter_loss_terms(loss: nn.Module, path: str = "loss") -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(path, module)`` for every leaf loss that receives the head output directly.

    Unwraps ``CompositeLoss`` recursively without descending into opaque custom wrapper modules.
    """
    if isinstance(loss, CompositeLoss):
        for name, child in loss.losses.items():
            yield from iter_loss_terms(child, f"{path}.{name}")
        return
    yield path, loss


def _validate_term_name(name: str) -> None:
    if not name or "." in name or hasattr(nn.ModuleDict(), name):
        raise ConfigError(f"CompositeLoss: invalid or reserved loss term name {name!r}. Rename it.")


def _validate_weight(name: str, weight: float) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0.0:
        raise ConfigError(f"CompositeLoss: weight for '{name}' must be a finite nonnegative number, got {weight!r}.")
    return float(weight)
