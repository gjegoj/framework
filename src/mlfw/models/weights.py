"""Strict weight loading for external and framework checkpoints."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from mlfw.core import ConfigError

log = logging.getLogger(__name__)


def load_backbone_weights(
    module: nn.Module,
    checkpoint_path: str | Path,
    *,
    strip_prefixes: Sequence[str] = (),
    ignored_prefixes: Sequence[str] = (),
) -> None:
    """Strictly load weights from ``checkpoint_path`` into ``module``, dropping only declared head prefixes.

    Args:
        module (nn.Module): Target module whose full ``state_dict`` must be satisfied.
        checkpoint_path (str | Path): Path to a raw ``state_dict`` or wrapped (``state_dict`` / ``model``) checkpoint.
        strip_prefixes (Sequence[str]): Optional wrapper prefixes (after ``"model."``) to strip when aligning keys.
        ignored_prefixes (Sequence[str]): Known head/auxiliary key prefixes allowed to be discarded.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise ConfigError(f"Checkpoint file not found: '{path}'.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConfigError(f"Failed to load checkpoint '{path}': {exc}") from exc

    if isinstance(payload, Mapping):
        payload = next((payload[k] for k in ("state_dict", "model") if isinstance(payload.get(k), Mapping)), payload)

    if not isinstance(payload, Mapping) or not payload or not all(isinstance(v, Tensor) for v in payload.values()):
        raise ConfigError(f"Checkpoint '{path}' does not contain a readable tensor state_dict.")

    state: dict[str, Tensor] = {str(key): value for key, value in payload.items()}
    wanted = set(module.state_dict())

    for prefix in ("model.", *strip_prefixes):
        if any(key.startswith(prefix) for key in wanted):
            continue
        if matched := {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}:
            state = matched

    ignored = tuple(ignored_prefixes)
    filtered = {key: value for key, value in state.items() if not (ignored and key.startswith(ignored))}

    missing = sorted(wanted - filtered.keys())
    unexpected = sorted(filtered.keys() - wanted)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing {len(missing)} key(s) (e.g. {missing[:3]})")
        if unexpected:
            details.append(f"unexpected {len(unexpected)} key(s) (e.g. {unexpected[:3]})")
        raise ConfigError(f"Checkpoint '{path}' does not match {type(module).__name__}: {'; '.join(details)}.")

    try:
        module.load_state_dict(filtered, strict=True)
    except RuntimeError as exc:
        raise ConfigError(
            f"Checkpoint '{path}' has incompatible tensor shapes for {type(module).__name__}: {exc}",
        ) from exc

    log.info(
        "Loaded %d tensors into %s from '%s' (ignored %d head/aux tensors).",
        len(filtered),
        type(module).__name__,
        path,
        len(state) - len(filtered),
    )
