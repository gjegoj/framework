"""Centralized strict Pydantic type checking for component constructor arguments."""

from __future__ import annotations

import enum
import inspect
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import GenericAlias, UnionType
from typing import Any, Literal, TypeAliasType, Union, get_args, get_origin, get_type_hints

from pydantic import ConfigDict, TypeAdapter, ValidationError

from mlfw.config.introspect import unwrap_callable
from mlfw.config.schema import ComponentConfig
from mlfw.core.errors import ConfigError
from mlfw.core.registry import TypeCoercer

_STRICT_CONFIG = ConfigDict(strict=True, allow_inf_nan=False)
_SCALAR_LEAVES: frozenset[type] = frozenset({bool, int, float, str, Path, type(None)})


def validate_param_types(
    target: Callable[..., Any],
    user_kwargs: Mapping[str, Any],
    coercers: Mapping[type, TypeCoercer],
    *,
    label: str,
    allow_nested_targets: bool = False,
) -> None:
    """Validate user-supplied component arguments against whitelisted constructor type hints.

    Args:
        target (Callable[..., Any]): Resolved component class or factory callable.
        user_kwargs (Mapping[str, Any]): User-provided keyword arguments to validate (never mutated).
        coercers (Mapping[type, TypeCoercer]): Registered coercers; matching hints are skipped so coercion runs.
        label (str): Component identifier included in raised ``ConfigError`` messages.
        allow_nested_targets (bool): When ``True``, skip parameters holding a ``ComponentConfig`` or a dict
            containing ``"_target_"`` recursively inside ``dict``/``list`` containers.
    """
    if not user_kwargs:
        return

    unwrapped = unwrap_callable(target)
    callable_target = unwrapped.__init__ if inspect.isclass(unwrapped) else unwrapped
    try:
        hints = get_type_hints(callable_target)
    except NameError, TypeError, AttributeError:
        return

    for name, value in user_kwargs.items():
        if name not in hints:
            continue
        if allow_nested_targets and _contains_nested_target(value):
            continue
        normalized = _normalize_annotation(hints[name], coercers, frozenset())
        if normalized is None:
            continue
        candidate = _coerce_lists_to_tuples(value, normalized)
        adapter = _get_type_adapter(normalized)
        try:
            adapter.validate_python(candidate)
        except ValidationError as exc:
            summary = _format_validation_error(exc)
            raise ConfigError(f"Component '{label}' parameter '{name}': {summary}") from exc


def _normalize_annotation(ann: Any, coercers: Mapping[type, TypeCoercer], seen: frozenset[int]) -> Any | None:
    if isinstance(ann, TypeAliasType):
        alias_id = id(ann)
        return None if alias_id in seen else _normalize_annotation(ann.__value__, coercers, seen | {alias_id})
    if isinstance(ann, type):
        return _normalize_type(ann, coercers)
    origin = get_origin(ann)
    if origin is Literal:
        return ann
    return _normalize_generic(origin, get_args(ann), coercers, seen)


def _normalize_type(ann: type[Any], coercers: Mapping[type, TypeCoercer]) -> Any | None:
    if ann in coercers:
        return None
    if ann in _SCALAR_LEAVES:
        return str | Path if ann is Path else ann
    if issubclass(ann, enum.StrEnum):
        values = tuple(member.value for member in ann)
        return Union[(ann, Literal[values])] if values else ann  # noqa: UP007
    return None


def _normalize_generic(
    origin: Any,
    args: tuple[Any, ...],
    coercers: Mapping[type, TypeCoercer],
    seen: frozenset[int],
) -> Any | None:
    result: Any | None = None
    if origin in (Union, UnionType):
        norm_arms = [_normalize_annotation(arm, coercers, seen) for arm in args]
        if norm_arms and all(arm is not None for arm in norm_arms):
            result = Union[tuple(norm_arms)]  # noqa: UP007
    elif origin in (list, Sequence) and len(args) == 1:
        norm_item = _normalize_annotation(args[0], coercers, seen)
        if norm_item is not None:
            list_alias = GenericAlias(list, (norm_item,))
            result = list_alias if origin is list else Union[(list_alias, GenericAlias(tuple, (norm_item, Ellipsis)))]  # noqa: UP007
    elif origin is tuple:
        result = _normalize_tuple(args, coercers, seen)
    elif origin in (dict, Mapping) and len(args) == 2:
        norm_key = _normalize_annotation(args[0], coercers, seen)
        norm_val = _normalize_annotation(args[1], coercers, seen)
        if norm_key is not None and norm_val is not None:
            result = GenericAlias(dict, (norm_key, norm_val))
    return result


def _normalize_tuple(args: tuple[Any, ...], coercers: Mapping[type, TypeCoercer], seen: frozenset[int]) -> Any | None:
    if not args:
        return None
    if len(args) == 2 and args[1] is Ellipsis:
        norm_item = _normalize_annotation(args[0], coercers, seen)
        return GenericAlias(tuple, (norm_item, Ellipsis)) if norm_item is not None else None
    norm_items = [_normalize_annotation(item, coercers, seen) for item in args]
    return GenericAlias(tuple, tuple(norm_items)) if all(item is not None for item in norm_items) else None


def _coerce_lists_to_tuples(value: Any, hint: Any) -> Any:
    """Convert incoming lists to tuples only where ``hint`` expects a tuple, without mutating inputs."""
    origin = get_origin(hint)
    args = get_args(hint)

    if origin is tuple:
        return _coerce_tuple(value, args)
    if origin is list and isinstance(value, list) and len(args) == 1:
        return [_coerce_lists_to_tuples(item, args[0]) for item in value]
    if origin is dict and isinstance(value, dict) and len(args) == 2:
        return {
            _coerce_lists_to_tuples(key, args[0]): _coerce_lists_to_tuples(item, args[1]) for key, item in value.items()
        }
    if origin in (Union, UnionType):
        return _coerce_union(value, args)
    return value


def _coerce_tuple(value: Any, args: tuple[Any, ...]) -> Any:
    if not isinstance(value, list | tuple):
        return value
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_coerce_lists_to_tuples(item, args[0]) for item in value)
    if len(value) == len(args):
        return tuple(_coerce_lists_to_tuples(item, item_hint) for item, item_hint in zip(value, args, strict=True))
    return tuple(value) if isinstance(value, list) else value


def _coerce_union(value: Any, args: tuple[Any, ...]) -> Any:
    if isinstance(value, list):
        list_arms = [arm for arm in args if get_origin(arm) is list]
        if list_arms:
            return _coerce_lists_to_tuples(value, list_arms[0]) if len(list_arms) == 1 else value
        tuple_arms = [arm for arm in args if get_origin(arm) is tuple]
        if len(tuple_arms) == 1:
            return _coerce_lists_to_tuples(value, tuple_arms[0])
        return tuple(value) if tuple_arms else value
    target_origin = tuple if isinstance(value, tuple) else dict if isinstance(value, dict) else None
    if target_origin is not None:
        arms = [arm for arm in args if get_origin(arm) is target_origin]
        return _coerce_lists_to_tuples(value, arms[0]) if len(arms) == 1 else value
    return value


def _contains_nested_target(value: Any) -> bool:
    if isinstance(value, ComponentConfig):
        return True
    if isinstance(value, dict):
        return "_target_" in value or any(_contains_nested_target(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_nested_target(item) for item in value)
    return False


@lru_cache(maxsize=256)
def _cached_type_adapter(annotation: Any) -> TypeAdapter[Any]:
    return TypeAdapter(annotation, config=_STRICT_CONFIG)


def _get_type_adapter(annotation: Any) -> TypeAdapter[Any]:
    try:
        return _cached_type_adapter(annotation)
    except TypeError:
        return TypeAdapter(annotation, config=_STRICT_CONFIG)


def _format_validation_error(exc: ValidationError) -> str:
    errors = exc.errors(include_url=False, include_context=False)
    if not errors:
        return "invalid value."
    parts: list[str] = []
    for err in errors[:3]:
        loc = ".".join(str(item) for item in err["loc"])
        msg = err["msg"]
        parts.append(f"{loc}: {msg}" if loc else msg)
    if len(errors) > 3:
        parts.append(f"(+{len(errors) - 3} more)")
    return "; ".join(parts)
