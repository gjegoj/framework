"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.config.components import ComponentConfig
from src.config.loader import load_raw_config
from src.core.errors import ConfigError


class RunConfig(BaseModel):
    """Run identity, reproducibility, and output paths."""

    model_config = ConfigDict(extra="forbid")

    name: str = "experiment"
    seed: int = 42
    output_dir: Path = Path("outputs/experiment")


class LoaderConfig(BaseModel):
    """DataLoader runtime settings."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=32, ge=1)
    num_workers: int = Field(default=4, ge=0)
    pin_memory: bool = True
    persistent_workers: bool = False
    sampler: ComponentConfig | None = None


class DataConfig(BaseModel):
    """Dataset source, splits, input/target columns, and loader config."""

    model_config = ConfigDict(extra="forbid")

    source: ComponentConfig
    split: ComponentConfig
    inputs: dict[str, ComponentConfig] = Field(min_length=1)
    targets: dict[str, ComponentConfig] = Field(default_factory=dict)
    loader: LoaderConfig = Field(default_factory=LoaderConfig)
    max_samples: int | None = Field(default=None, ge=1)


class InputTransformsConfig(BaseModel):
    """Explicit sample transform pipelines per split for one input stream."""

    model_config = ConfigDict(extra="forbid")

    train: list[ComponentConfig] = Field(default_factory=list)
    val: list[ComponentConfig] = Field(default_factory=list)
    test: list[ComponentConfig] | None = None


class ModelConfig(BaseModel):
    """Model backbone configuration."""

    model_config = ConfigDict(extra="forbid")

    backbone: ComponentConfig


class TaskConfig(ComponentConfig):
    """Per-task config inheriting `type:` / `target:` selection grammar."""

    target_column: str | None = None
    weight: float = Field(default=1.0, ge=0.0)
    lr: float | None = Field(default=None, gt=0.0)
    head: ComponentConfig | None = None
    loss: ComponentConfig | None = None
    metrics: dict[str, ComponentConfig] | None = None


class TrainingConfig(BaseModel):
    """Optimizer, scheduler, and trainer settings."""

    model_config = ConfigDict(extra="forbid")

    optimizer: ComponentConfig
    scheduler: ComponentConfig | None = None
    max_epochs: int = Field(default=10, ge=1)
    precision: str = "32-true"
    accelerator: str = "auto"
    devices: int | list[int] | str = "auto"
    grad_clip: float | None = Field(default=None, gt=0.0)
    accumulate_grad_batches: int = Field(default=1, ge=1)


class ExperimentConfig(BaseModel):
    """Top-level validated experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    run: RunConfig = Field(default_factory=RunConfig)
    data: DataConfig
    transforms: dict[str, InputTransformsConfig] = Field(default_factory=dict)
    model: ModelConfig
    tasks: dict[str, TaskConfig] = Field(min_length=1)
    training: TrainingConfig
    callbacks: dict[str, ComponentConfig] = Field(default_factory=dict)
    tracking: dict[str, ComponentConfig] = Field(default_factory=dict)
    export: dict[str, ComponentConfig] = Field(default_factory=dict)


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> ExperimentConfig:
    """Load, resolve, and validate a YAML experiment config into `ExperimentConfig`."""
    raw: dict[str, Any] = load_raw_config(path, overrides=overrides)
    try:
        return ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed for '{path}':\n{exc}") from exc
