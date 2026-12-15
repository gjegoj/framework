"""Signature introspection utilities for CLI `inspect` and JSON Schema generation."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ParamSummary:
    """Introspected constructor parameter metadata."""

    name: str
    type_repr: str
    default_repr: str
    required: bool


@dataclass(frozen=True, slots=True)
class CallableSummary:
    """First-line docstring and constructor parameter table of a callable."""

    description: str
    parameters: list[ParamSummary]


def read_parameters(target: Callable[..., Any]) -> Mapping[str, inspect.Parameter] | None:
    """Return inspectable signature parameters, or None when the signature is unreadable."""
    try:
        sig = inspect.signature(target)
    except (ValueError, TypeError):
        return None
    return {
        name: param
        for name, param in sig.parameters.items()
        if name != "self" and param.kind is not inspect.Parameter.VAR_POSITIONAL
    }


def unwrap_callable(target: Callable[..., Any]) -> Callable[..., Any]:
    """Unwrap nested `functools.partial` wrappers to the underlying callable."""
    current: Any = target
    while isinstance(current, functools.partial):
        current = current.func
    return current  # type: ignore[no-any-return]


def inspect_callable(target: Callable[..., Any]) -> CallableSummary:
    """Extract first-line docstring and constructor parameter table from any callable."""
    doc = inspect.getdoc(unwrap_callable(target)) or ""
    first_line = doc.splitlines()[0].strip() if doc else ""
    params_map = read_parameters(target) or {}
    summaries: list[ParamSummary] = []
    for name, param in params_map.items():
        if param.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_KEYWORD}:
            continue
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            type_repr = "Any"
        else:
            type_repr = ann if isinstance(ann, str) else inspect.formatannotation(ann)
        required = param.default is inspect.Parameter.empty
        default_repr = "<required>" if required else repr(param.default)
        summaries.append(
            ParamSummary(name=name, type_repr=type_repr, default_repr=default_repr, required=required),
        )
    return CallableSummary(description=first_line, parameters=summaries)
