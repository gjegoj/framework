"""OmegaConf-based YAML config loader with extends, vars, interpolations, and CLI overrides."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from mlfw.core.errors import ConfigError


def _ensure_resolvers() -> None:
    if not OmegaConf.has_resolver("now"):
        OmegaConf.register_resolver(
            "now",
            lambda fmt="%Y-%m-%d_%H-%M-%S": datetime.now().strftime(fmt),
        )


def _normalize_extends(raw_extends: Any, current_path: Path) -> list[Path]:
    if raw_extends is None:
        return []
    if isinstance(raw_extends, str):
        items = [raw_extends]
    elif isinstance(raw_extends, list) and all(isinstance(item, str) for item in raw_extends):
        items = list(raw_extends)
    else:
        raise ConfigError(f"'extends' in '{current_path}' must be a path string or list of path strings.")
    return [(current_path.parent / item).resolve() for item in items]


def _load_merged_tree(path: Path, stack: tuple[Path, ...]) -> DictConfig:
    resolved = path.resolve()
    if resolved in stack:
        cycle = " -> ".join(str(p) for p in (*stack, resolved))
        raise ConfigError(f"Cyclic 'extends' detected: {cycle}")
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: '{resolved}'")

    try:
        loaded = OmegaConf.load(resolved)
    except (OmegaConfBaseException, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to parse YAML '{resolved}': {exc}") from exc

    if not isinstance(loaded, DictConfig):
        raise ConfigError(f"Root of config '{resolved}' must be a YAML mapping.")

    next_stack = (*stack, resolved)
    container = OmegaConf.to_container(loaded, resolve=False)
    if not isinstance(container, dict):
        raise ConfigError(f"Root of config '{resolved}' must be a YAML mapping.")

    raw_extends = container.pop("extends", None)
    parent_paths = _normalize_extends(raw_extends, resolved)
    current_cfg = OmegaConf.create(container)

    if not parent_paths:
        return current_cfg

    merged_parents = [_load_merged_tree(parent, next_stack) for parent in parent_paths]
    merged = OmegaConf.merge(*merged_parents, current_cfg)
    if not isinstance(merged, DictConfig):
        raise ConfigError(f"Merged config for '{resolved}' must be a mapping.")
    return merged


def _prune_null_sections(data: dict[str, Any], sections: Sequence[str]) -> None:
    for section in sections:
        block = data.get(section)
        if isinstance(block, dict):
            data[section] = {key: value for key, value in block.items() if value is not None}


def load_raw_config(
    path: str | Path,
    overrides: Sequence[str] | None = None,
    *,
    prune_null_sections: Sequence[str] = (),
) -> dict[str, Any]:
    """Load YAML with `extends:`, `vars:`, `${...}` interpolation, and CLI dotlist overrides."""
    _ensure_resolvers()
    merged = _load_merged_tree(Path(path), stack=())

    if overrides:
        try:
            override_cfg = OmegaConf.from_dotlist(list(overrides))
            combined = OmegaConf.merge(merged, override_cfg)
        except OmegaConfBaseException as exc:
            raise ConfigError(f"Invalid CLI override {list(overrides)}: {exc}") from exc
        if not isinstance(combined, DictConfig):
            raise ConfigError("Merged configuration must remain a mapping.")
        merged = combined

    try:
        resolved = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    except OmegaConfBaseException as exc:
        raise ConfigError(f"Failed to resolve config variables/interpolations: {exc}") from exc

    if not isinstance(resolved, dict):
        raise ConfigError("Resolved configuration root must be a mapping.")

    result: dict[str, Any] = {str(key): value for key, value in resolved.items() if key != "vars"}
    _prune_null_sections(result, prune_null_sections)
    return result
