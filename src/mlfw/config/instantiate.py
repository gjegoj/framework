"""Framework-agnostic recursive component resolution and instantiation."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Collection, Mapping
from types import UnionType
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from mlfw.config.introspect import read_parameters
from mlfw.core.errors import ConfigError, RegistryError
from mlfw.core.registry import CATALOG, Registry, TypeCoercer


class ComponentConfig(BaseModel):
    """Uniform component declaration using `_target_` (registry name or dotted Python path)."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    target: str = Field(alias="_target_", min_length=1)

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Component '_target_' cannot be empty or whitespace.")
        return cleaned

    @property
    def label(self) -> str:
        """Human-readable identifier of the declared component."""
        return self.target

    def params(self) -> dict[str, Any]:
        """Keyword parameters declared alongside `_target_`."""
        return dict(self.model_extra or {})


def locate_target(target: str) -> Callable[..., Any]:
    """Import and validate a callable from a dotted Python path (`pkg.mod.Cls`)."""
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
    return obj  # type: ignore[no-any-return]


def resolve_callable(config: ComponentConfig, registry: Registry[Any] | None = None) -> Callable[..., Any]:
    """Resolve `config` by dotted import path or registered/fallback short name."""
    if "." in config.target:
        return locate_target(config.target)
    if registry is None:
        raise ConfigError(
            f"Component '{config.target}' uses a short name where no registry is bound; "
            "provide a dotted path 'module.Callable' instead.",
        )
    return registry.get(config.target)


def _validate_user_kwargs(
    params_map: Mapping[str, inspect.Parameter] | None,
    label: str,
    user_kwargs: Mapping[str, Any],
    *,
    injected: Collection[str] = (),
) -> None:
    if params_map is None:
        return

    positional_only = [
        name
        for name, param in params_map.items()
        if param.kind is inspect.Parameter.POSITIONAL_ONLY and param.default is inspect.Parameter.empty
    ]
    if positional_only:
        raise ConfigError(
            f"Component '{label}' requires positional-only parameter(s) {positional_only} "
            "and cannot be constructed from a component config.",
        )

    keyword_names = {
        name
        for name, param in params_map.items()
        if param.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    }
    accepts_extra = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params_map.values())
    unknown = sorted(set(user_kwargs) - keyword_names)
    if unknown and not accepts_extra:
        accepted = ", ".join(sorted(keyword_names)) or "<none>"
        raise ConfigError(f"Component '{label}' does not accept {unknown}; accepted parameters: [{accepted}].")

    missing = sorted(
        name
        for name in keyword_names
        if name not in user_kwargs and name not in injected and params_map[name].default is inspect.Parameter.empty
    )
    if missing:
        raise ConfigError(f"Component '{label}' missing required parameter(s): {missing}.")


def _direct_hint_types(hint: Any) -> tuple[Any, ...]:
    origin = get_origin(hint)
    if origin is Annotated:
        return _direct_hint_types(get_args(hint)[0])
    if origin in {Union, UnionType}:
        return get_args(hint)
    if origin is None:
        return (hint,)
    return ()


def _coerce_typed_args(
    target: Callable[..., Any],
    kwargs: dict[str, Any],
    coercers: Mapping[type, TypeCoercer],
    *,
    label: str,
) -> dict[str, Any]:
    if not coercers or not kwargs:
        return kwargs

    callable_obj = target.__init__ if inspect.isclass(target) else target
    try:
        hints = get_type_hints(callable_obj)
    except (NameError, TypeError, AttributeError):
        return kwargs

    result = dict(kwargs)
    for name, value in kwargs.items():
        if value is None:
            continue
        hint = hints.get(name)
        if hint is None:
            continue
        hint_types = _direct_hint_types(hint)
        for target_type, coercer in coercers.items():
            if target_type in hint_types and not isinstance(value, target_type):
                try:
                    result[name] = coercer(value)
                except Exception as exc:
                    raise ConfigError(f"Failed to coerce parameter '{name}' of '{label}': {exc}") from exc
                break
    return result


def _resolve_nested(
    value: Any,
    registry: Registry[Any] | None,
    coercers: Mapping[type, TypeCoercer],
) -> Any:
    if isinstance(value, ComponentConfig):
        return instantiate(value, registry, coercers=coercers)
    if isinstance(value, dict):
        if "_target_" in value:
            try:
                nested_cfg = ComponentConfig.model_validate(value)
            except ValidationError as exc:
                raise ConfigError(f"Invalid nested component config: {exc}") from exc
            return instantiate(nested_cfg, registry, coercers=coercers)
        return {k: _resolve_nested(v, registry, coercers) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_nested(item, registry, coercers) for item in value]
    return value


def _call_factory(
    factory: Callable[..., Any],
    config: ComponentConfig,
    registry: Registry[Any] | None,
    *,
    params_map: Mapping[str, inspect.Parameter] | None,
    extra_kwargs: Mapping[str, Any],
    coercers: Mapping[type, TypeCoercer],
) -> Any:
    resolved_user_kwargs = {key: _resolve_nested(val, registry, coercers) for key, val in config.params().items()}
    _validate_user_kwargs(params_map, config.label, resolved_user_kwargs, injected=extra_kwargs)
    collisions = sorted(set(resolved_user_kwargs) & set(extra_kwargs))
    if collisions:
        raise ConfigError(
            f"Component '{config.label}' received conflicting framework-injected parameter(s): {collisions}.",
        )
    call_kwargs = _coerce_typed_args(factory, {**resolved_user_kwargs, **extra_kwargs}, coercers, label=config.label)
    try:
        return factory(**call_kwargs)
    except TypeError as exc:
        raise ConfigError(f"Failed to instantiate '{config.label}' with {sorted(call_kwargs)}: {exc}") from exc


def _validate_nested_value(
    value: Any,
    registry: Registry[Any] | None,
    *,
    section: str,
) -> None:
    if isinstance(value, ComponentConfig):
        validate_component(value, registry, section=section)
    elif isinstance(value, dict):
        if "_target_" in value:
            prefix = f"[{section}] " if section else ""
            try:
                nested_cfg = ComponentConfig.model_validate(value)
            except ValidationError as exc:
                raise ConfigError(f"{prefix}Invalid nested component config: {exc}") from exc
            validate_component(nested_cfg, registry, section=section)
        else:
            for item in value.values():
                _validate_nested_value(item, registry, section=section)
    elif isinstance(value, list):
        for item in value:
            _validate_nested_value(item, registry, section=section)


def validate_component(
    config: ComponentConfig,
    registry: Registry[Any] | None = None,
    *,
    section: str = "",
    injected: Collection[str] = (),
) -> None:
    """Resolve `config` and verify its declared and framework-injected parameters."""
    prefix = f"[{section}] " if section else ""
    try:
        factory = resolve_callable(config, registry)
        params_map = read_parameters(factory)
        _validate_user_kwargs(params_map, config.label, config.params(), injected=injected)
    except (ConfigError, RegistryError) as exc:
        msg = str(exc)
        if prefix and not msg.startswith(prefix):
            raise ConfigError(f"{prefix}{msg}") from exc
        raise ConfigError(msg) from exc

    for value in config.params().values():
        _validate_nested_value(value, registry, section=section)


@overload
def instantiate[T](
    config: ComponentConfig,
    registry: Registry[T],
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **kwargs: Any,
) -> T: ...


@overload
def instantiate(
    config: ComponentConfig,
    registry: None = None,
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **kwargs: Any,
) -> Any: ...


def instantiate(
    config: ComponentConfig,
    registry: Registry[Any] | None = None,
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **kwargs: Any,
) -> Any:
    """Resolve and construct `config` (recursively building nested components) with explicit `kwargs`."""
    factory = resolve_callable(config, registry)
    params_map = read_parameters(factory)
    active_coercers = CATALOG.type_coercers() if coercers is None else coercers
    return _call_factory(
        factory,
        config,
        registry,
        params_map=params_map,
        extra_kwargs=kwargs,
        coercers=active_coercers,
    )


@overload
def instantiate_with_context[T](
    config: ComponentConfig,
    registry: Registry[T],
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **context: Any,
) -> T: ...


@overload
def instantiate_with_context(
    config: ComponentConfig,
    registry: None = None,
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **context: Any,
) -> Any: ...


def instantiate_with_context(
    config: ComponentConfig,
    registry: Registry[Any] | None = None,
    /,
    *,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **context: Any,
) -> Any:
    """Construct `config`, passing only those `context` keys named in the callable's signature."""
    factory = resolve_callable(config, registry)
    params_map = read_parameters(factory)
    accepted_context = (
        {
            key: value
            for key, value in context.items()
            if key in params_map and params_map[key].kind is not inspect.Parameter.POSITIONAL_ONLY
        }
        if params_map is not None
        else {}
    )
    active_coercers = CATALOG.type_coercers() if coercers is None else coercers
    return _call_factory(
        factory,
        config,
        registry,
        params_map=params_map,
        extra_kwargs=accepted_context,
        coercers=active_coercers,
    )
