"""Component config contract (`type:` or `target:`) and instantiation helpers."""

from __future__ import annotations

import importlib
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from src.core.errors import ConfigError
from src.core.registry import Registry


class ComponentConfig(BaseModel):
    """Uniform component block accepting either built-in `type:` or custom `target:`."""

    model_config = ConfigDict(extra="allow")

    type: str | None = None
    target: str | None = None

    @model_validator(mode="after")
    def _validate_selector(self) -> ComponentConfig:
        has_type = bool(self.type and self.type.strip())
        has_target = bool(self.target and self.target.strip())
        if has_type == has_target:
            raise ValueError("Component config must specify exactly one non-empty 'type' or 'target'.")
        return self

    def params(self) -> dict[str, Any]:
        """Return keyword parameters declared alongside `type:` or `target:`."""
        return dict(self.model_extra or {})


def instantiate_target(target: str, /, **kwargs: Any) -> Any:
    """Import a callable by dotted path (`pkg.module.Obj`) and call it with kwargs."""
    if "." not in target:
        raise ConfigError(f"Invalid target '{target}': expected dotted path 'module.Callable'.")

    module_name, attr_name = target.rsplit(".", maxsplit=1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"Failed to import module '{module_name}' for target '{target}': {exc}") from exc

    obj = getattr(module, attr_name, None)
    if obj is None:
        raise ConfigError(f"Module '{module_name}' has no attribute '{attr_name}' (target '{target}').")
    if not callable(obj):
        raise ConfigError(f"Target '{target}' resolved to {type(obj).__name__}, which is not callable.")

    try:
        return obj(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"Failed to instantiate '{target}' with {sorted(kwargs)}: {exc}") from exc


def build_component[T](config: ComponentConfig, registry: Registry[T], /, **extra_kwargs: Any) -> T:
    """Build a component from either `target:` or a registered `type:` entry."""
    if config.target is not None:
        merged_kwargs = {**config.params(), **extra_kwargs}
        return instantiate_target(config.target, **merged_kwargs)  # type: ignore[no-any-return]

    if config.type is None:
        raise ConfigError(f"Component in '{registry.category}' is missing both 'type' and 'target'.")
    entry = registry.get(config.type)
    try:
        typed_cfg = entry.config_model.model_validate(config.params())
    except ValidationError as exc:
        raise ConfigError(f"Invalid parameters for {registry.category} '{config.type}': {exc}") from exc
    return entry.factory(typed_cfg, **extra_kwargs)
