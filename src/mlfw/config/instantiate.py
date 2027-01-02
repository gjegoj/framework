"""Framework-agnostic recursive component resolution and instantiation."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Collection, Mapping
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from pydantic import ValidationError

from mlfw.config._typecheck import validate_param_types
from mlfw.config.introspect import read_parameters, unwrap_callable
from mlfw.config.schema import ComponentConfig
from mlfw.core.errors import ConfigError, RegistryError
from mlfw.core.registry import CATALOG, Registry, TypeCoercer


def resolve_callable(config: ComponentConfig, registry: Registry[Any] | None = None) -> Callable[..., Any]:
    """Resolve `config` by dotted import path or registered/fallback short name."""
    if "." in config.target:
        return _locate_target(config.target)
    if registry is None:
        raise ConfigError(
            f"Component '{config.target}' uses a short name where no registry is bound; "
            "provide a dotted path 'module.Callable' instead.",
        )
    return registry.get(config.target)


def validate_component(
    config: ComponentConfig,
    registry: Registry[Any] | None = None,
    *,
    section: str = "",
    injected: Collection[str] = (),
    framework_kwargs: Collection[str] = (),
) -> None:
    """Check a component signature without constructing it.

    Assembly always passes `framework_kwargs`. Names in `injected` may come from
    optional context, so their absence from the declaration is allowed.
    """
    prefix = f"[{section}] " if section else ""
    user_kwargs = config.extra_kwargs()
    try:
        factory = resolve_callable(config, registry)
        _validate_kwargs(
            read_parameters(factory),
            config.target,
            user_kwargs,
            framework_kwargs=framework_kwargs,
            deferred_params=injected,
        )
        active_coercers = registry.type_coercers() if registry is not None else CATALOG.type_coercers()
        validate_param_types(
            factory,
            user_kwargs,
            active_coercers,
            label=config.target,
            allow_nested_targets=True,
        )
    except (ConfigError, RegistryError) as exc:
        message = str(exc)
        if prefix and not message.startswith(prefix):
            raise ConfigError(f"{prefix}{message}") from exc
        raise ConfigError(message) from exc

    for key, value in user_kwargs.items():
        _validate_nested(value, registry, section=f"{section}.{key}" if section else key)


def instantiate(
    config: ComponentConfig,
    registry: Registry[Any] | None = None,
    /,
    *,
    context: Mapping[str, Any] | None = None,
    coercers: Mapping[type, TypeCoercer] | None = None,
    **kwargs: Any,
) -> Any:
    """Resolve and construct `config`, recursively building nested `_target_` entries.

    Args:
        config (ComponentConfig): Component declaration (`_target_` plus keyword parameters).
        registry (Registry[Any] | None): Optional registry for short-name lookup and nested components.
        context (Mapping[str, Any] | None): Optional framework context; only keys present in the callable
            signature are forwarded.
        coercers (Mapping[type, TypeCoercer] | None): Defaults to the registry's converters, or the global
            catalog's converters when no registry is supplied.
        **kwargs (Any): Explicit framework-injected keyword arguments passed unconditionally.
    """
    factory = resolve_callable(config, registry)
    parameters = read_parameters(factory)
    active_coercers = (
        (registry.type_coercers() if registry is not None else CATALOG.type_coercers())
        if coercers is None
        else coercers
    )

    accepted_context = (
        {
            key: value
            for key, value in context.items()
            if key in parameters and parameters[key].kind is not inspect.Parameter.POSITIONAL_ONLY
        }
        if context and parameters is not None
        else {}
    )
    injected_kwargs = {**accepted_context, **kwargs}
    user_kwargs = {
        key: _resolve_nested(value, registry, active_coercers) for key, value in config.extra_kwargs().items()
    }
    _validate_kwargs(parameters, config.target, user_kwargs, framework_kwargs=injected_kwargs)

    if collisions := sorted(set(user_kwargs) & set(injected_kwargs)):
        raise ConfigError(
            f"Component '{config.target}' received conflicting framework-injected parameter(s): {collisions}.",
        )
    validate_param_types(
        factory,
        user_kwargs,
        active_coercers,
        label=config.target,
        allow_nested_targets=False,
    )
    call_kwargs = _coerce_args(factory, {**user_kwargs, **injected_kwargs}, active_coercers, label=config.target)
    try:
        return factory(**call_kwargs)
    except TypeError as exc:
        raise ConfigError(f"Failed to instantiate '{config.target}' with {sorted(call_kwargs)}: {exc}") from exc


def _locate_target(target: str) -> Callable[..., Any]:
    module_name, attribute_name = target.rsplit(".", maxsplit=1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"Failed to import module '{module_name}' for target '{target}': {exc}") from exc

    resolved = getattr(module, attribute_name, None)
    if resolved is None:
        raise ConfigError(f"Module '{module_name}' has no attribute '{attribute_name}' (target '{target}').")
    if not callable(resolved):
        raise ConfigError(f"Target '{target}' resolved to {type(resolved).__name__}, which is not callable.")
    return resolved  # type: ignore[no-any-return]


def _validate_kwargs(
    parameters: Mapping[str, inspect.Parameter] | None,
    label: str,
    user_kwargs: Mapping[str, Any],
    *,
    framework_kwargs: Collection[str],
    deferred_params: Collection[str] = (),
) -> None:
    if parameters is None:
        return

    positional_only = [
        name
        for name, parameter in parameters.items()
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY and parameter.default is inspect.Parameter.empty
    ]
    if positional_only:
        raise ConfigError(
            f"Component '{label}' requires positional-only parameter(s) {positional_only} "
            "and cannot be constructed from a component config.",
        )

    keyword_names = {
        name
        for name, parameter in parameters.items()
        if parameter.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
    }
    accepts_extra = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
    if not accepts_extra:
        if unsupported := sorted(set(framework_kwargs) - keyword_names):
            raise ConfigError(f"Component '{label}' must accept {unsupported} supplied by the framework.")
        if unknown := sorted(set(user_kwargs) - keyword_names):
            accepted = ", ".join(sorted(keyword_names)) or "<none>"
            raise ConfigError(f"Component '{label}' does not accept {unknown}; accepted parameters: [{accepted}].")

    missing = sorted(
        name
        for name in keyword_names.difference(user_kwargs, framework_kwargs, deferred_params)
        if parameters[name].default is inspect.Parameter.empty
    )
    if missing:
        raise ConfigError(f"Component '{label}' missing required parameter(s): {missing}.")


def _coerce_args(
    target: Callable[..., Any],
    kwargs: dict[str, Any],
    coercers: Mapping[type, TypeCoercer],
    *,
    label: str,
) -> dict[str, Any]:
    if not coercers or not kwargs:
        return kwargs

    unwrapped = unwrap_callable(target)
    callable_target = unwrapped.__init__ if inspect.isclass(unwrapped) else unwrapped
    try:
        hints = get_type_hints(callable_target)
    except NameError, TypeError, AttributeError:
        return kwargs

    coerced = dict(kwargs)
    for name, value in kwargs.items():
        if value is None or (hint := hints.get(name)) is None:
            continue
        if get_origin(hint) in (Union, UnionType):
            choices = [item for item in get_args(hint) if item is not type(None)]
            if len(choices) != 1:
                continue
            hint = choices[0]
        if not isinstance(hint, type) or hint not in coercers or isinstance(value, hint):
            continue
        try:
            coerced[name] = coercers[hint](value)
        except Exception as exc:
            raise ConfigError(f"Failed to coerce parameter '{name}' of '{label}': {exc}") from exc
    return coerced


def _parse_nested_component(value: dict[str, Any], *, prefix: str = "") -> ComponentConfig:
    try:
        return ComponentConfig.model_validate(value)
    except ValidationError as exc:
        raise ConfigError(f"{prefix}Invalid nested component config: {exc}") from exc


def _resolve_nested(value: Any, registry: Registry[Any] | None, coercers: Mapping[type, TypeCoercer]) -> Any:
    if isinstance(value, ComponentConfig):
        return instantiate(value, registry, coercers=coercers)
    if isinstance(value, dict):
        if "_target_" in value:
            return instantiate(_parse_nested_component(value), registry, coercers=coercers)
        return {key: _resolve_nested(item, registry, coercers) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_nested(item, registry, coercers) for item in value]
    return value


def _validate_nested(value: Any, registry: Registry[Any] | None, *, section: str) -> None:
    if isinstance(value, ComponentConfig):
        validate_component(value, registry, section=section)
    elif isinstance(value, dict):
        if "_target_" in value:
            prefix = f"[{section}] " if section else ""
            validate_component(_parse_nested_component(value, prefix=prefix), registry, section=section)
        else:
            for key, item in value.items():
                _validate_nested(item, registry, section=f"{section}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_nested(item, registry, section=f"{section}[{index}]")
