"""Typed Pydantic v2 schema, loader, and YAML formatter for HPO sweeps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from mlfw.config.loader import _apply_overrides, _ensure_resolvers
from mlfw.config.schema import ComponentConfig
from mlfw.core.errors import ConfigError


def _require_non_blank(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty or whitespace.")
    return cleaned


def _require_non_blank_keys(mapping: Mapping[str, Any], *, field_name: str) -> dict[str, Any]:
    for key in mapping:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys cannot be empty or whitespace, got {key!r}.")
    return dict(mapping)


def _coerce_int_to_float(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _validate_non_blank_path(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        raise ValueError("Path cannot be empty or whitespace.")
    return value


class ObjectiveConfig(BaseModel):
    """Validation metric and optimization direction for an HPO study."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(min_length=1, description="Logged validation metric name starting with 'val/'.")
    direction: Literal["minimize", "maximize"] = Field(description="Optimization direction.")

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("objective.metric cannot be empty or whitespace.")
        if any(ch.isspace() for ch in value):
            raise ValueError(f"objective.metric cannot contain whitespace, got {value!r}.")
        if not value.startswith("val/") or value == "val/":
            raise ValueError(f"objective.metric must start with 'val/' followed by a metric name, got {value!r}.")
        return value


class FloatRange(BaseModel):
    """Continuous floating-point search dimension."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["float"] = Field(description="Search node discriminator.")
    low: StrictFloat = Field(allow_inf_nan=False, description="Inclusive lower bound.")
    high: StrictFloat = Field(allow_inf_nan=False, description="Inclusive upper bound.")
    log: StrictBool = Field(default=False, description="Sample in log space when true.")
    step: StrictFloat | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Optional quantization step size.",
    )

    @field_validator("low", "high", "step", mode="before")
    @classmethod
    def _coerce_bounds(cls, value: Any) -> Any:
        return _coerce_int_to_float(value)

    @model_validator(mode="after")
    def _validate_range(self) -> Self:
        if self.low >= self.high:
            raise ValueError(f"FloatRange requires low < high, got low={self.low}, high={self.high}.")
        if self.step is not None and self.step <= 0.0:
            raise ValueError(f"FloatRange step must be > 0, got {self.step}.")
        if self.log:
            if self.step is not None:
                raise ValueError("FloatRange cannot combine log=True with step.")
            if self.low <= 0.0:
                raise ValueError(f"FloatRange with log=True requires low > 0, got {self.low}.")
        return self


class IntRange(BaseModel):
    """Discrete integer search dimension."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["int"] = Field(description="Search node discriminator.")
    low: StrictInt = Field(description="Inclusive lower bound.")
    high: StrictInt = Field(description="Inclusive upper bound.")
    log: StrictBool = Field(default=False, description="Sample in log space when true.")
    step: StrictInt = Field(default=1, ge=1, description="Integer step size (>= 1).")

    @model_validator(mode="after")
    def _validate_range(self) -> Self:
        if self.low >= self.high:
            raise ValueError(f"IntRange requires low < high, got low={self.low}, high={self.high}.")
        if self.log:
            if self.step != 1:
                raise ValueError(f"IntRange with log=True requires step=1, got {self.step}.")
            if self.low < 1:
                raise ValueError(f"IntRange with log=True requires low >= 1, got {self.low}.")
        return self


class CategoricalRange(BaseModel):
    """Finite discrete choice search dimension."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["categorical"] = Field(description="Search node discriminator.")
    choices: list[Any] = Field(min_length=1, description="Non-empty list of candidate values.")


class ChoiceVariant(BaseModel):
    """One named branch of a conditional choice node."""

    model_config = ConfigDict(extra="forbid")

    overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Static dotlist-style config overrides applied when this variant is selected.",
    )
    params: dict[str, SearchNode] = Field(
        default_factory=dict,
        description="Nested search parameters active only when this variant is selected.",
    )

    @field_validator("overrides")
    @classmethod
    def _validate_overrides(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _require_non_blank_keys(value, field_name="ChoiceVariant.overrides")

    @field_validator("params")
    @classmethod
    def _validate_params(cls, value: dict[str, SearchNode]) -> dict[str, SearchNode]:
        return _require_non_blank_keys(value, field_name="ChoiceVariant.params")


class ChoiceRange(BaseModel):
    """Conditional branching node selecting one named variant and its nested parameters."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = Field(description="Search node discriminator.")
    variants: dict[str, ChoiceVariant] = Field(min_length=1, description="Named branch variants.")

    @field_validator("variants")
    @classmethod
    def _validate_variants(cls, value: dict[str, ChoiceVariant]) -> dict[str, ChoiceVariant]:
        return _require_non_blank_keys(value, field_name="ChoiceRange.variants")


SearchNode = Annotated[FloatRange | IntRange | CategoricalRange | ChoiceRange, Field(discriminator="type")]


class ClearmlHpoConfig(BaseModel):
    """Optional ClearML summary tracking configuration for an HPO study."""

    model_config = ConfigDict(extra="forbid")

    project_name: str | None = Field(default=None, description="Optional ClearML project name override.")
    summary: StrictBool = Field(default=True, description="Whether to report an HPO summary task to ClearML.")

    @field_validator("project_name")
    @classmethod
    def _validate_project_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, field_name="clearml.project_name")


def _default_sampler() -> ComponentConfig:
    return ComponentConfig(target="TPESampler", seed=42)


def _default_pruner() -> ComponentConfig:
    return ComponentConfig(target="MedianPruner", n_startup_trials=5, n_warmup_steps=3)


class HpoConfig(BaseModel):
    """Top-level validated hyperparameter optimization study configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Study name.")
    base_config: Path = Field(description="Base experiment YAML path (relative to HPO YAML when loaded from disk).")
    output_dir: Path | None = Field(default=None, description="Optional root directory for study outputs.")
    objective: ObjectiveConfig = Field(description="Metric and direction to optimize.")
    n_trials: StrictInt | None = Field(default=None, ge=1, description="Optional maximum number of trials.")
    timeout_minutes: StrictFloat | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional study wall-clock timeout in minutes.",
    )
    keep_checkpoints: Literal["best", "all", "none"] = Field(
        default="best",
        description="Checkpoint retention policy across trials.",
    )
    max_consecutive_failures: StrictInt = Field(
        default=5,
        ge=1,
        description="Abort the study after this many consecutive failed trials.",
    )
    overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Static overrides applied to the base experiment config for every trial.",
    )
    sampler: ComponentConfig = Field(
        default_factory=_default_sampler,
        description="Optuna sampler component (`_target_` and kwargs).",
    )
    pruner: ComponentConfig | None = Field(
        default_factory=_default_pruner,
        description="Optuna pruner component (`_target_` and kwargs); set null to disable pruning.",
    )
    search_space: dict[str, SearchNode] = Field(
        min_length=1,
        description="Named search dimensions and conditional branches.",
    )
    clearml: ClearmlHpoConfig = Field(
        default_factory=ClearmlHpoConfig,
        description="ClearML summary tracking options.",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _require_non_blank(value, field_name="name")

    @field_validator("base_config", "output_dir", mode="before")
    @classmethod
    def _validate_paths(cls, value: Any) -> Any:
        return _validate_non_blank_path(value)

    @field_validator("timeout_minutes", mode="before")
    @classmethod
    def _coerce_timeout(cls, value: Any) -> Any:
        return _coerce_int_to_float(value)

    @field_validator("overrides")
    @classmethod
    def _validate_overrides(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _require_non_blank_keys(value, field_name="overrides")

    @field_validator("search_space")
    @classmethod
    def _validate_search_space(cls, value: dict[str, SearchNode]) -> dict[str, SearchNode]:
        return _require_non_blank_keys(value, field_name="search_space")


ChoiceVariant.model_rebuild()
ChoiceRange.model_rebuild()
HpoConfig.model_rebuild()


def load_hpo_config(path: str | Path, overrides: Sequence[str] | None = None) -> HpoConfig:
    """Load, apply CLI overrides, resolve interpolations, and validate an HPO YAML config.

    Args:
        path (str | Path): Path to the HPO YAML file.
        overrides (Sequence[str] | None): Optional dotlist CLI overrides (e.g. `["n_trials=10", "pruner=null"]`).

    Returns:
        Validated `HpoConfig` with a relative `base_config` resolved against the HPO YAML's parent directory.

    Raises:
        ConfigError: If the file cannot be read, parsed, resolved, or validated.
    """
    _ensure_resolvers()
    resolved_path = Path(path).resolve()
    if not resolved_path.is_file():
        raise ConfigError(f"HPO config file not found: '{resolved_path}'")

    try:
        loaded = OmegaConf.load(resolved_path)
    except (OmegaConfBaseException, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to parse HPO YAML '{resolved_path}': {exc}") from exc

    if not isinstance(loaded, DictConfig):
        raise ConfigError(f"Root of HPO config '{resolved_path}' must be a YAML mapping.")

    if overrides:
        _apply_overrides(loaded, overrides)

    try:
        resolved = OmegaConf.to_container(loaded, resolve=True, throw_on_missing=True)
    except OmegaConfBaseException as exc:
        raise ConfigError(f"Failed to resolve HPO config variables/interpolations in '{resolved_path}': {exc}") from exc

    if not isinstance(resolved, dict):
        raise ConfigError(f"Resolved HPO config root in '{resolved_path}' must be a mapping.")

    try:
        config = HpoConfig.model_validate(resolved, by_alias=True, by_name=False)
    except ValidationError as exc:
        raise ConfigError(f"HPO configuration validation failed for '{resolved_path}':\n{exc}") from exc

    if not config.base_config.is_absolute():
        config = config.model_copy(update={"base_config": (resolved_path.parent / config.base_config).resolve()})
    return config


def format_hpo_yaml(config: HpoConfig) -> str:
    """Render a validated `HpoConfig` as compact YAML preserving explicit nulls.

    Args:
        config (HpoConfig): Validated HPO configuration to serialize.

    Returns:
        YAML string representation suitable for reloading with `load_hpo_config`.
    """
    rendered = yaml.safe_dump(
        config.model_dump(mode="json", by_alias=True),
        default_flow_style=None,
        sort_keys=False,
        allow_unicode=True,
    )
    return str(rendered)
