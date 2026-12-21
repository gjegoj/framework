"""Shared epoch threshold validation and resolution for schedule-aware callbacks and transforms."""

from __future__ import annotations

import math

from mlfw.core import ConfigError


def validate_epoch_threshold(value: int | float | None, *, field: str) -> int | float | None:
    """Validate an optional epoch threshold: integer >= 1 or open fraction in (0, 1)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"{field} must be an int >= 1, float in (0, 1), or None, got {value!r}.")
    if isinstance(value, int):
        if value < 1:
            raise ConfigError(f"{field} integer epoch count must be >= 1, got {value!r}.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise ConfigError(
                f"{field} fraction must be in (0, 1), got {value!r}. "
                "Omit it for the default boundary or pass an integer >= 1 for epoch count.",
            )
        return value
    raise ConfigError(f"{field} must be an int >= 1, float in (0, 1), or None, got {type(value).__name__}.")


def resolve_epoch_threshold(value: int | float | None, max_epochs: int | None, *, field: str) -> int | None:
    """Convert an integer epoch or fraction of ``max_epochs`` into a 0-based epoch index."""
    if value is None or isinstance(value, int):
        return value
    if max_epochs is None or max_epochs < 1:
        raise ConfigError(f"{field}={value!r} requires finite training.max_epochs >= 1, got {max_epochs!r}.")
    return math.ceil(round(value * max_epochs, 9))
