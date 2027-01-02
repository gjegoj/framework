"""OmegaConf-based YAML config loader with extends, vars, interpolations, and CLI overrides."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from omegaconf import MISSING, DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, OmegaConfBaseException
from pydantic import ValidationError

from mlfw.config.schema import ExperimentConfig
from mlfw.core.errors import ConfigError
from mlfw.core.taxonomy import Category

PRUNE_NULL_SECTIONS: tuple[str, ...] = (Category.CALLBACKS, Category.EXPORT, Category.TRACKING)
_TARGET_KEY = "_target_"
_REPLACE_KEY = "_replace_"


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
    elif isinstance(raw_extends, ListConfig) and all(isinstance(item, str) for item in raw_extends):
        items = list(raw_extends)
    else:
        raise ConfigError(f"'extends' in '{current_path}' must be a path string or list of path strings.")
    return [(current_path.parent / item).resolve() for item in items]


def _validate_replace_directive(node: DictConfig, key: Any, value: Any, path: str, child: str) -> None:
    if path == "":
        raise ConfigError("'_replace_' cannot be used at the configuration root.")
    if child == "vars._replace_":
        raise ConfigError(f"'{child}' cannot be used on 'vars'.")
    if OmegaConf.is_interpolation(node, key) or OmegaConf.is_missing(node, key) or value is not True:
        raise ConfigError(f"{child} must be literal true.")


def _validate_directives(node: Any, path: str = "") -> None:
    """Validate `_target_` and `_replace_` directives before layers merge and variables resolve."""
    if isinstance(node, DictConfig):
        for key, value in node.items_ex(resolve=False):
            child = f"{path}.{key!s}" if path else str(key)
            if key == _TARGET_KEY:
                if OmegaConf.is_interpolation(node, key) or OmegaConf.is_missing(node, key):
                    raise ConfigError(f"{child} requires a literal component name or dotted Python path.")
                if isinstance(value, str):
                    node[key] = value.strip()
            elif key == _REPLACE_KEY:
                _validate_replace_directive(node, key, value, path, child)
            else:
                _validate_directives(value, child)
    elif isinstance(node, ListConfig):
        for index in range(len(node)):
            if not OmegaConf.is_interpolation(node, index) and not OmegaConf.is_missing(node, index):
                _validate_directives(node[index], f"{path}[{index}]")


def _strip_replace_markers(node: Any) -> None:
    """Remove `_replace_` markers recursively without resolving interpolations or missing values."""
    if isinstance(node, DictConfig):
        if _REPLACE_KEY in node:
            del node[_REPLACE_KEY]
        for _, value in list(node.items_ex(resolve=False)):
            _strip_replace_markers(value)
    elif isinstance(node, ListConfig):
        for index in range(len(node)):
            if not OmegaConf.is_interpolation(node, index) and not OmegaConf.is_missing(node, index):
                _strip_replace_markers(node[index])


def _is_target_swap(original: DictConfig, update: DictConfig) -> bool:
    return _TARGET_KEY in original and _TARGET_KEY in update and original[_TARGET_KEY] != update[_TARGET_KEY]


def _merge(base: DictConfig, patch: DictConfig) -> None:
    """Replace mappings/containers on `_replace_`, `_target_` swaps, and `dict <-> list` switches."""
    references: list[tuple[DictConfig, int | str, str, DictConfig]] = []

    def prepare(current: DictConfig, changes: DictConfig) -> None:
        for key, update in list(changes.items_ex(resolve=False)):
            present = key in current
            is_interp = present and isinstance(key, int | str) and OmegaConf.is_interpolation(current, key)
            if isinstance(update, ListConfig):
                _strip_replace_markers(update)
                if is_interp or (present and isinstance(current.get(key), DictConfig)):
                    current[key] = None
                continue
            if not isinstance(update, DictConfig):
                continue
            if _REPLACE_KEY in update:
                _strip_replace_markers(update)
                if present:
                    current[key] = None
                continue
            if is_interp and isinstance(key, int | str):
                # Keep dependents from reading a stale value in chains such as test -> val -> train.
                _, reference = current.items_ex(resolve=False, keys=[key])[0]
                references.append((current, key, reference, update))
                current[key] = MISSING
                del changes[key]
                continue
            original = current.get(key) if present else None
            if isinstance(original, DictConfig) and not _is_target_swap(original, update):
                prepare(original, update)
                continue
            _strip_replace_markers(update)
            if isinstance(original, DictConfig | ListConfig):
                current[key] = None

    prepare(base, patch)
    base.merge_with(patch)
    while references:
        pending = []
        for parent, key, reference, update in references:
            parent[key] = reference
            try:
                source = parent[key]
            except InterpolationToMissingValueError:
                parent[key] = MISSING
                pending.append((parent, key, reference, update))
                if len(pending) == len(references):
                    raise
                continue
            # Assigning the resolved mapping makes a local copy for this reference.
            parent[key] = source
            _merge(parent, DictConfig({key: update}))
        references = pending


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

    _validate_directives(loaded)
    parent_paths = _normalize_extends(loaded.pop("extends", None), resolved)
    if not parent_paths:
        return loaded

    next_stack = (*stack, resolved)
    merged = _load_merged_tree(parent_paths[0], next_stack)
    _strip_replace_markers(merged)
    for parent in parent_paths[1:]:
        _merge(merged, _load_merged_tree(parent, next_stack))
    _merge(merged, loaded)
    return merged


def _apply_overrides(config: DictConfig, overrides: Sequence[str]) -> None:
    """All CLI arguments form one layer, so a selector never discards sibling arguments."""
    patch = DictConfig({})
    explicit_mapping_paths: set[tuple[Any, ...]] = set()
    for argument in overrides:
        key, _, value = argument.partition("=")
        if not key.strip() or not value.strip():
            raise ConfigError(f"Invalid CLI override '{argument}'. Expected key=value. Use null for removal.")
        try:
            if key.startswith(("vars.", "vars[")) or key == "vars":
                _validate_variable_override(config, key)
            patch.merge_with_dotlist([argument])
            if value.lstrip().startswith("{"):
                explicit_mapping_paths.add(_extract_override_path(key))
        except (OmegaConfBaseException, yaml.YAMLError, TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid CLI override '{argument}'. {exc}") from exc

    _validate_directives(patch)
    _validate_list_overrides(config, patch, explicit_mapping_paths, overrides)
    try:
        _merge(config, patch)
    except (OmegaConfBaseException, TypeError) as exc:
        hint = " Override the whole list instead." if any("[" in arg.partition("=")[0] for arg in overrides) else ""
        raise ConfigError(f"Invalid CLI overrides {list(overrides)}.{hint} {exc}") from exc


def _extract_override_path(key: str) -> tuple[Any, ...]:
    marker = DictConfig({})
    marker.merge_with_dotlist([f"{key}=null"])
    path: list[Any] = []
    node: Any = marker
    while isinstance(node, DictConfig) and len(node) == 1:
        segment, child = next(iter(node.items_ex(resolve=False)))
        path.append(segment)
        node = child
    return tuple(path)


def _lookup_config_child(node: DictConfig, key: Any) -> tuple[bool, Any]:
    if key in node:
        lookup = key
    elif isinstance(key, str) and key.isdigit() and int(key) in node:
        lookup = int(key)
    else:
        return False, None
    try:
        return True, node[lookup]
    except OmegaConfBaseException:
        return False, None


def _validate_list_overrides(
    config: DictConfig,
    patch: DictConfig,
    explicit_mapping_paths: set[tuple[Any, ...]],
    overrides: Sequence[str],
) -> None:
    """Reject implicit element-level dotlist edits into existing or interpolated lists."""

    def walk(current: Any, changes: DictConfig, prefix: tuple[Any, ...]) -> None:
        if not isinstance(current, DictConfig):
            return
        for key, update in changes.items_ex(resolve=False):
            if not isinstance(update, DictConfig):
                continue
            path = (*prefix, key)
            if path in explicit_mapping_paths or _REPLACE_KEY in update:
                continue
            found, original = _lookup_config_child(current, key)
            if not found:
                continue
            if isinstance(original, ListConfig):
                raise ConfigError(f"Invalid CLI overrides {list(overrides)}. Override the whole list instead.")
            if isinstance(original, DictConfig):
                walk(original, update, path)

    walk(config, patch, ())


def _validate_variable_override(config: DictConfig, key: str) -> None:
    variables = config.get("vars")
    if not isinstance(variables, DictConfig):
        raise ConfigError("Declare variables in 'vars' first.")
    OmegaConf.set_struct(variables, True)
    # A recursive merge can silently turn a scalar or ??? into a mapping. Check the
    # explicit key against the original declarations using OmegaConf's own path syntax.
    OmegaConf.update(DictConfig({"vars": variables}), key, None, merge=False)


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
    """Resolve inheritance, CLI overrides and interpolations. Return the mapping without `vars`."""
    _ensure_resolvers()
    try:
        merged = _load_merged_tree(Path(path), stack=())
    except (OmegaConfBaseException, TypeError) as exc:
        raise ConfigError(f"Failed to compose '{path}': {exc}") from exc

    _strip_replace_markers(merged)

    if overrides:
        _apply_overrides(merged, overrides)

    try:
        resolved = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    except OmegaConfBaseException as exc:
        raise ConfigError(f"Failed to resolve config variables/interpolations: {exc}") from exc

    if not isinstance(resolved, dict):
        raise ConfigError("Resolved configuration root must be a mapping.")

    result: dict[str, Any] = {str(key): value for key, value in resolved.items() if key != "vars"}
    _prune_null_sections(result, prune_null_sections)
    return result


def format_config_yaml(config: ExperimentConfig) -> str:
    """Render a validated `ExperimentConfig` as compact YAML (`default_flow_style=None`)."""
    rendered = yaml.safe_dump(
        config.model_dump(mode="json", by_alias=True),
        default_flow_style=None,
        sort_keys=False,
        allow_unicode=True,
    )
    return str(rendered)


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> ExperimentConfig:
    """Load, resolve, and validate a YAML experiment config into `ExperimentConfig`."""
    raw: dict[str, Any] = load_raw_config(
        path,
        overrides=overrides,
        prune_null_sections=PRUNE_NULL_SECTIONS,
    )
    try:
        return ExperimentConfig.model_validate(raw, by_alias=True, by_name=False)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed for '{path}':\n{exc}") from exc
