"""Strict weight loading for external and framework checkpoints."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from mlfw.core import ConfigError

log = logging.getLogger(__name__)


def read_state_dict(path: Path) -> dict[str, Tensor]:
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
    return {str(key): value for key, value in payload.items()}


def _matches_prefix(key: str, prefixes: tuple[str, ...]) -> bool:
    return any(
        key.startswith(prefix) if prefix.endswith(".") else (key == prefix or key.startswith(f"{prefix}."))
        for prefix in prefixes
    )


def apply_state_dict(
    module: nn.Module,
    state: Mapping[str, Tensor],
    *,
    source: str | Path,
    strip_prefixes: Sequence[str] = (),
    ignored_prefixes: Sequence[str] = (),
    allow_missing_prefixes: Sequence[str] = (),
    root_prefix: str = "model.",
) -> None:
    """Strictly apply an already-read tensor ``state`` into ``module``, dropping only declared prefixes."""
    wanted = set(module.state_dict())
    allowed_missing = tuple(allow_missing_prefixes)
    required = {key for key in wanted if not (allowed_missing and _matches_prefix(key, allowed_missing))}

    current: Mapping[str, Tensor] = state
    candidate_prefixes = ((root_prefix,) if root_prefix else ()) + tuple(strip_prefixes)
    for prefix in candidate_prefixes:
        if required and required <= current.keys():
            break
        if matched := {key.removeprefix(prefix): value for key, value in current.items() if key.startswith(prefix)}:
            current = matched

    ignored = tuple(ignored_prefixes)
    filtered = {key: value for key, value in current.items() if not (ignored and _matches_prefix(key, ignored))}

    all_missing = wanted - filtered.keys()
    missing = sorted(key for key in all_missing if not (allowed_missing and _matches_prefix(key, allowed_missing)))
    kept_missing_count = len(all_missing) - len(missing)
    unexpected = sorted(filtered.keys() - wanted)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing {len(missing)} key(s) (e.g. {missing[:3]})")
        if unexpected:
            details.append(f"unexpected {len(unexpected)} key(s) (e.g. {unexpected[:3]})")
        raise ConfigError(f"Checkpoint '{source}' does not match {type(module).__name__}: {'; '.join(details)}.")

    try:
        module.load_state_dict(filtered, strict=not allowed_missing)
    except RuntimeError as exc:
        raise ConfigError(
            f"Checkpoint '{source}' has incompatible tensor shapes for {type(module).__name__}: {exc}",
        ) from exc

    notes: list[str] = []
    if ignored_count := len(current) - len(filtered):
        notes.append(f"ignored {ignored_count} head/aux tensors")
    if kept_missing_count:
        notes.append(f"left {kept_missing_count} new tensors initialized")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    log.info("Loaded %d tensors into %s from '%s'%s.", len(filtered), type(module).__name__, source, suffix)


def load_weights(
    module: nn.Module,
    checkpoint_path: str | Path,
    *,
    strip_prefixes: Sequence[str] = (),
    ignored_prefixes: Sequence[str] = (),
    allow_missing_prefixes: Sequence[str] = (),
    root_prefix: str = "model.",
) -> None:
    """Strictly load weights from ``checkpoint_path`` into ``module``, dropping only declared prefixes.

    Extracts the ``root_prefix`` subtree from Lightning checkpoints (default ``'model.'``, ignoring task
    losses and metrics) or loads a direct ``state_dict`` checkpoint.

    Args:
        module (nn.Module): Target module whose full ``state_dict`` must be satisfied.
        checkpoint_path (str | Path): Path to a raw ``state_dict`` or wrapped (``state_dict`` / ``model``) checkpoint.
        strip_prefixes (Sequence[str]): Optional wrapper prefixes (after ``root_prefix``) to strip when aligning keys.
        ignored_prefixes (Sequence[str]): Known head/auxiliary key prefixes allowed to be discarded.
        allow_missing_prefixes (Sequence[str]): Submodule prefixes permitted to be absent from ``checkpoint_path``.
        root_prefix (str): Primary subtree prefix in Lightning checkpoints (defaults to ``'model.'``).
    """
    path = Path(checkpoint_path)
    apply_state_dict(
        module,
        read_state_dict(path),
        source=path,
        strip_prefixes=strip_prefixes,
        ignored_prefixes=ignored_prefixes,
        allow_missing_prefixes=allow_missing_prefixes,
        root_prefix=root_prefix,
    )
