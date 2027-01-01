"""Search space sampling, OmegaConf dotlist formatting, and GridSampler construction."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from mlfw.config import CategoricalRange, ChoiceRange, FloatRange, IntRange, SearchNode
from mlfw.core import ConfigError


@dataclass(frozen=True)
class SampledTrial:
    """Materialized trial parameters and dotlist overrides sampled from a search space.

    Attributes:
        overrides (list[str]): Dotlist config overrides to apply to the base experiment config.
        params (dict[str, Any]): Clean user-facing parameter values for logging and CSV export.
        optuna_params (dict[str, Any]): Internal Optuna parameter names and stored values.
    """

    overrides: list[str]
    params: dict[str, Any]
    optuna_params: dict[str, Any]


def _is_optuna_primitive(value: Any) -> bool:
    return value is None or isinstance(value, bool | int | float | str)


def _encode_categorical_choices(key: str, choices: Sequence[Any]) -> tuple[list[str], dict[str, Any]] | None:
    if all(_is_optuna_primitive(choice) for choice in choices):
        return None

    encoded_map: dict[str, Any] = {}
    for choice in choices:
        try:
            encoded = json.dumps(choice, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"Categorical search parameter '{key}' contains a value that cannot be JSON-encoded: {choice!r}. {exc}"
            ) from exc
        if encoded in encoded_map:
            raise ConfigError(f"Categorical search parameter '{key}' contains duplicate encoded choice {encoded!r}.")
        encoded_map[encoded] = choice
    return list(encoded_map.keys()), encoded_map


def format_dotlist_value(value: Any) -> str:
    """Format a Python value as an OmegaConf dotlist literal preserving exact type and value.

    Strings, lists, and dicts are JSON-encoded so values like ``"true"``, ``"0"``, dotted names,
    and strings containing spaces survive ``OmegaConf.from_dotlist`` without coercion.

    Args:
        value (Any): Value to format for a dotlist override.

    Returns:
        Literal string suitable for the right-hand side of ``key=value`` in ``OmegaConf.from_dotlist``.

    Raises:
        ConfigError: If ``value`` is non-finite or not JSON-serializable.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"Dotlist override value must be finite, got {value!r}.")
        return repr(value)
    if isinstance(value, str | list | dict):
        try:
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Dotlist override value is not valid JSON: {value!r}. {exc}") from exc
    raise ConfigError(f"Unsupported dotlist override value type '{type(value).__name__}': {value!r}.")


def format_dotlist_override(key: str, value: Any) -> str:
    """Format a ``key=value`` dotlist override string.

    Args:
        key (str): Non-blank dotted configuration path.
        value (Any): Value to format via :func:`format_dotlist_value`.

    Returns:
        Formatted ``key=value`` override string.

    Raises:
        ConfigError: If ``key`` is blank or ``value`` cannot be formatted.
    """
    if not key.strip():
        raise ConfigError(f"Dotlist override key cannot be empty or whitespace, got {key!r}.")
    return f"{key}={format_dotlist_value(value)}"


def _suggest_nodes(
    trial: Any,
    nodes: Mapping[str, SearchNode],
    *,
    prefix: str,
    overrides: list[str],
    params: dict[str, Any],
    optuna_params: dict[str, Any],
) -> None:
    for key, node in nodes.items():
        optuna_name = f"{prefix}{key}"
        if isinstance(node, FloatRange):
            value = trial.suggest_float(optuna_name, node.low, node.high, log=node.log, step=node.step)
            overrides.append(format_dotlist_override(key, value))
            params[key] = value
            optuna_params[optuna_name] = value
        elif isinstance(node, IntRange):
            value = trial.suggest_int(optuna_name, node.low, node.high, log=node.log, step=node.step)
            overrides.append(format_dotlist_override(key, value))
            params[key] = value
            optuna_params[optuna_name] = value
        elif isinstance(node, CategoricalRange):
            encoded = _encode_categorical_choices(key, node.choices)
            if encoded is None:
                selected = trial.suggest_categorical(optuna_name, list(node.choices))
                value = selected
            else:
                encoded_choices, encoded_map = encoded
                selected = trial.suggest_categorical(optuna_name, encoded_choices)
                value = encoded_map[selected]
            overrides.append(format_dotlist_override(key, value))
            params[key] = value
            optuna_params[optuna_name] = selected
        elif isinstance(node, ChoiceRange):
            variant_name: str = trial.suggest_categorical(optuna_name, list(node.variants))
            params[key] = variant_name
            optuna_params[optuna_name] = variant_name
            variant = node.variants[variant_name]
            for override_key, override_value in variant.overrides.items():
                overrides.append(format_dotlist_override(override_key, override_value))
            _suggest_nodes(
                trial,
                variant.params,
                prefix=f"{optuna_name}.{variant_name}/",
                overrides=overrides,
                params=params,
                optuna_params=optuna_params,
            )


def suggest_trial(trial: Any, search_space: Mapping[str, SearchNode]) -> SampledTrial:
    """Sample all active parameters for a single Optuna trial.

    Conditional ``choice`` branch parameters are namespaced in Optuna as
    ``<choice_key>.<variant>/<param_key>`` so distinct variants targeting the same config path
    never collide on distribution bounds, while emitted overrides and user-facing ``params``
    retain clean dotted config paths.

    Args:
        trial (Any): Optuna trial (or compatible mock) exposing ``suggest_*`` methods.
        search_space (Mapping[str, SearchNode]): Validated HPO search space mapping.

    Returns:
        :class:`SampledTrial` containing dotlist overrides, user-facing params, and Optuna params.

    Raises:
        ConfigError: If a categorical parameter has duplicate encoded choices or an override value is invalid.
    """
    overrides: list[str] = []
    params: dict[str, Any] = {}
    optuna_params: dict[str, Any] = {}
    _suggest_nodes(
        trial,
        search_space,
        prefix="",
        overrides=overrides,
        params=params,
        optuna_params=optuna_params,
    )
    return SampledTrial(overrides=overrides, params=params, optuna_params=optuna_params)


def _expand_node_cases(key: str, node: SearchNode) -> list[list[str]]:
    if isinstance(node, FloatRange | IntRange):
        return [[format_dotlist_override(key, node.low)]]
    if isinstance(node, CategoricalRange):
        return [[format_dotlist_override(key, node.choices[0])]]

    cases: list[list[str]] = []
    for variant in node.variants.values():
        static_overrides = [format_dotlist_override(k, v) for k, v in variant.overrides.items()]
        for nested in sample_validation_cases(variant.params):
            cases.append([*static_overrides, *nested])
    return cases


def sample_validation_cases(search_space: Mapping[str, SearchNode]) -> list[list[str]]:
    """Build representative dotlist override lists covering every ``choice`` variant at least once.

    When the search space contains no ``choice`` nodes, returns a single representative list.

    Args:
        search_space (Mapping[str, SearchNode]): Validated HPO search space mapping.

    Returns:
        List of dotlist override lists for pre-flight config validation.
    """
    if not search_space:
        return [[]]
    per_key = [_expand_node_cases(key, node) for key, node in search_space.items()]
    total = max(len(cases) for cases in per_key)
    combined: list[list[str]] = []
    for index in range(total):
        overrides: list[str] = []
        for cases in per_key:
            overrides.extend(cases[index % len(cases)])
        combined.append(overrides)
    return combined


def _enumerate_float_grid(low_val: float, high_val: float, step_val: float) -> list[float]:
    low = Decimal(str(low_val))
    high = Decimal(str(high_val))
    step = Decimal(str(step_val))
    points: list[float] = []
    index = 0
    while (point := low + step * index) <= high:
        points.append(float(point))
        index += 1
    return points


def build_grid_search_space(search_space: Mapping[str, SearchNode]) -> tuple[dict[str, list[Any]], int]:
    """Build an Optuna ``GridSampler`` search space dictionary and total grid size.

    Non-primitive categorical choices are JSON-encoded to match :func:`suggest_trial`, and stepped
    float ranges use ``Decimal`` arithmetic to prevent floating-point endpoint overshoot.

    Args:
        search_space (Mapping[str, SearchNode]): Validated HPO search space mapping.

    Returns:
        Tuple of ``(grid_dict, total_grid_size)`` suitable for ``optuna.samplers.GridSampler``.

    Raises:
        ConfigError: If the search space includes a continuous float without ``step``, a ``choice``
            with nested ``params``, or duplicate encoded categorical choices.
    """
    grid: dict[str, list[Any]] = {}
    for key, node in search_space.items():
        if isinstance(node, CategoricalRange):
            encoded = _encode_categorical_choices(key, node.choices)
            grid[key] = list(node.choices) if encoded is None else encoded[0]
        elif isinstance(node, IntRange):
            grid[key] = list(range(node.low, node.high + 1, node.step))
        elif isinstance(node, FloatRange):
            if node.step is None:
                raise ConfigError(f"GridSampler requires an explicit 'step' on float search parameter '{key}'.")
            grid[key] = _enumerate_float_grid(node.low, node.high, node.step)
        elif isinstance(node, ChoiceRange):
            for variant_name, variant in node.variants.items():
                if variant.params:
                    raise ConfigError(
                        f"GridSampler does not support choice search parameter '{key}' with nested 'params' "
                        f"(variant '{variant_name}')."
                    )
            grid[key] = list(node.variants)
    total_size = math.prod(len(values) for values in grid.values())
    return grid, total_size
