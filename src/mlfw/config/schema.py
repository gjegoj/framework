"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mlfw.config.instantiate import ComponentConfig, validate_component
from mlfw.config.loader import load_raw_config
from mlfw.core.errors import ConfigError
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry

PRUNE_NULL_SECTIONS: tuple[str, ...] = ("callbacks", "export", "tracking")


class LogLevel(StrEnum):
    """Supported process logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class RunConfig(BaseModel):
    """Run identity, reproducibility, and output paths."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="experiment", description="Human-readable experiment run name.")
    seed: int = Field(default=42, description="Random seed for Python, NumPy, and PyTorch.")
    output_dir: Path = Field(default=Path("outputs/experiment"), description="Directory for checkpoints and logs.")
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Minimum console and file logging verbosity.")


class LoaderConfig(BaseModel):
    """DataLoader runtime settings."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=32, ge=1, description="Number of samples per mini-batch.")
    num_workers: int = Field(default=4, ge=0, description="Subprocess worker count for data loading.")
    pin_memory: bool = Field(default=True, description="Copy tensors into pinned host memory before GPU transfer.")
    persistent_workers: bool = Field(default=False, description="Keep worker processes alive between epochs.")
    sampler: ComponentConfig | None = Field(default=None, description="Optional custom sampler component.")


class DataConfig(BaseModel):
    """Dataset source, splits, input columns, and loader config."""

    model_config = ConfigDict(extra="forbid")

    source: ComponentConfig = Field(description="Dataset source component (`_target_`).")
    split: ComponentConfig | None = Field(
        default=None,
        description="Dataset split strategy; omit or set null when source provides pre-defined splits.",
    )
    inputs: dict[str, ComponentConfig] = Field(
        min_length=1,
        description="Named input streams (keys must match keys in `transforms`).",
    )
    loader: LoaderConfig = Field(default_factory=LoaderConfig, description="PyTorch DataLoader settings.")
    max_samples: int | None = Field(default=None, ge=1, description="Optional cap on samples for quick debug runs.")


class InputTransformsConfig(BaseModel):
    """Explicit sample transform pipelines per split for one input stream."""

    model_config = ConfigDict(extra="forbid")

    train: list[ComponentConfig] = Field(default_factory=list, description="Ordered transforms applied on train.")
    val: list[ComponentConfig] = Field(default_factory=list, description="Ordered transforms applied on val.")
    test: list[ComponentConfig] | None = Field(
        default=None,
        description="Test transforms; null reuses val transforms, empty list disables transforms.",
    )


class ModelConfig(BaseModel):
    """Model backbone configuration."""

    model_config = ConfigDict(extra="forbid")

    backbone: ComponentConfig = Field(description="Feature-extractor backbone component.")


class TaskConfig(ComponentConfig):
    """Per-task objective, target encoder, model head, and evaluation components."""

    target_encoder: ComponentConfig | None = Field(
        default=None,
        description="Target encoder component; null for self-supervised tasks.",
    )
    weight: float = Field(default=1.0, ge=0.0, description="Scalar loss weight in multi-task summation.")
    lr: float | None = Field(default=None, gt=0.0, description="Optional per-task learning rate override.")
    head: ComponentConfig | None = Field(default=None, description="Optional task head override.")
    loss: ComponentConfig | None = Field(default=None, description="Optional loss function override.")
    metrics: dict[str, ComponentConfig] = Field(
        default_factory=dict,
        description="Named metric components evaluated for this task.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_target_column(cls, values: Any) -> Any:
        if isinstance(values, dict) and "target_column" in values:
            raise ValueError("Declare the target through 'target_encoder' instead of legacy 'target_column'.")
        return values


class SchedulerConfig(ComponentConfig):
    """LR scheduler component plus Lightning stepping schedule metadata."""

    interval: Literal["epoch", "step"] = Field(
        default="epoch",
        description="Scheduler step frequency ('epoch' or 'step').",
    )
    monitor: str | None = Field(
        default=None,
        description="Metric name monitored by plateau schedulers (e.g. 'val/loss').",
    )


class TrainingConfig(BaseModel):
    """Optimizer, scheduler, and trainer settings."""

    model_config = ConfigDict(extra="forbid")

    optimizer: ComponentConfig = Field(description="Optimizer component (`_target_` and optimizer kwargs).")
    scheduler: SchedulerConfig | None = Field(default=None, description="Optional LR scheduler component.")
    max_epochs: int = Field(default=10, ge=1, description="Maximum training epochs.")
    precision: str = Field(default="32-true", description="Trainer numerical precision string.")
    accelerator: str = Field(default="auto", description="Compute accelerator ('auto', 'cpu', 'gpu', 'mps').")
    devices: int | list[int] | str = Field(default="auto", description="Device count, IDs, or 'auto'.")
    grad_clip: float | None = Field(default=None, gt=0.0, description="Gradient clipping norm threshold.")
    accumulate_grad_batches: int = Field(default=1, ge=1, description="Gradient accumulation steps.")


class ExperimentConfig(BaseModel):
    """Top-level validated experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    run: RunConfig = Field(default_factory=RunConfig, description="Run identity and logging settings.")
    data: DataConfig = Field(description="Dataset source, inputs, split, and loader settings.")
    transforms: dict[str, InputTransformsConfig] = Field(
        default_factory=dict,
        description="Per-input transform pipelines keyed by names from `data.inputs`.",
    )
    model: ModelConfig = Field(description="Model backbone configuration.")
    tasks: dict[str, TaskConfig] = Field(min_length=1, description="Named training tasks.")
    training: TrainingConfig = Field(description="Optimizer, scheduler, and trainer loop settings.")
    callbacks: dict[str, ComponentConfig] = Field(default_factory=dict, description="Optional trainer callbacks.")
    tracking: dict[str, ComponentConfig] = Field(default_factory=dict, description="Experiment tracking backends.")
    export: dict[str, ComponentConfig] = Field(default_factory=dict, description="Model export targets.")

    @model_validator(mode="after")
    def _validate_transform_keys(self) -> ExperimentConfig:
        unknown = sorted(set(self.transforms) - set(self.data.inputs))
        if unknown:
            raise ValueError(
                f"Transform input keys {unknown} do not match declared data.inputs {sorted(self.data.inputs)}.",
            )
        return self


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> ExperimentConfig:
    """Load, resolve, and validate a YAML experiment config into `ExperimentConfig`."""
    raw: dict[str, Any] = load_raw_config(
        path,
        overrides=overrides,
        prune_null_sections=PRUNE_NULL_SECTIONS,
    )
    try:
        return ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed for '{path}':\n{exc}") from exc


def _iter_component_slots(config: ExperimentConfig) -> list[tuple[str, str, ComponentConfig]]:
    slots: list[tuple[str, str, ComponentConfig]] = [
        ("data.source", "sources", config.data.source),
        ("model.backbone", "backbones", config.model.backbone),
        ("training.optimizer", "optimizers", config.training.optimizer),
    ]
    if config.data.split is not None:
        slots.append(("data.split", "splits", config.data.split))
    if config.data.loader.sampler is not None:
        slots.append(("data.loader.sampler", "samplers", config.data.loader.sampler))
    if config.training.scheduler is not None:
        slots.append(("training.scheduler", "schedulers", config.training.scheduler))

    slots.extend((f"data.inputs.{name}", "inputs", comp) for name, comp in config.data.inputs.items())

    for input_name, transforms_cfg in config.transforms.items():
        for split_name, steps in (
            ("train", transforms_cfg.train),
            ("val", transforms_cfg.val),
            ("test", transforms_cfg.test or ()),
        ):
            slots.extend(
                (f"transforms.{input_name}.{split_name}[{idx}]", "transforms", comp) for idx, comp in enumerate(steps)
            )

    for task_name, task_cfg in config.tasks.items():
        slots.append((f"tasks.{task_name}", "tasks", task_cfg))
        if task_cfg.target_encoder is not None:
            slots.append((f"tasks.{task_name}.target_encoder", "targets", task_cfg.target_encoder))
        if task_cfg.head is not None:
            slots.append((f"tasks.{task_name}.head", "heads", task_cfg.head))
        if task_cfg.loss is not None:
            slots.append((f"tasks.{task_name}.loss", "losses", task_cfg.loss))
        slots.extend(
            (f"tasks.{task_name}.metrics.{m_name}", "metrics", m_cfg) for m_name, m_cfg in task_cfg.metrics.items()
        )

    for section_name, mapping in (
        ("callbacks", config.callbacks),
        ("tracking", config.tracking),
        ("export", config.export),
    ):
        slots.extend((f"{section_name}.{name}", section_name, comp) for name, comp in mapping.items())

    return slots


def validate_experiment_components(
    config: ExperimentConfig,
    catalog: ComponentCatalog = CATALOG,
) -> None:
    """Resolve and signature-check declared components against loaded registries or dotted paths."""
    known = set(catalog.categories())
    injected_by_category = {
        "targets": frozenset({"name"}),
        "tasks": frozenset({"name", "weight", "loss"}),
        "heads": frozenset({"in_features", "out_features"}),
        "metrics": frozenset({"num_classes"}),
        "optimizers": frozenset({"params"}),
        "schedulers": frozenset({"optimizer"}),
    }
    for section, category, comp in _iter_component_slots(config):
        reg: Registry[Any] | None = catalog.registry(category) if category in known else None
        validate_component(comp, reg, section=section, injected=injected_by_category.get(category, ()))
