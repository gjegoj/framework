"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mlfw.config.instantiate import ComponentConfig, validate_component
from mlfw.config.loader import load_raw_config
from mlfw.core.errors import ConfigError
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry
from mlfw.core.taxonomy import Category

PRUNE_NULL_SECTIONS: tuple[str, ...] = (Category.CALLBACKS, Category.EXPORT, Category.TRACKING)

type Precision = Literal[
    "64-true",
    "32-true",
    "16-true",
    "bf16-true",
    "16-mixed",
    "bf16-mixed",
    "transformer-engine",
    "transformer-engine-float16",
]
type Accelerator = Literal["auto", "cpu", "gpu", "cuda", "mps", "tpu", "hpu"]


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


class ForwardSection(BaseModel):
    """Schema section forwarding unknown keys verbatim while blocking framework-owned keys."""

    model_config = ConfigDict(extra="allow")

    owned: ClassVar[Mapping[str, str]] = {}
    settled: ClassVar[Mapping[str, str]] = {}

    @model_validator(mode="after")
    def _reject_reserved_extra_keys(self) -> Self:
        extras = self.params()
        for key, location in self.owned.items():
            if key in extras:
                raise ValueError(f"Declare '{key}' once, at {location}.")
        for key, reason in self.settled.items():
            if key in extras:
                raise ValueError(f"'{key}' is managed by the framework: {reason}.")
        return self

    def params(self) -> dict[str, Any]:
        """Extra keyword arguments forwarded directly to the underlying library constructor."""
        return dict(self.model_extra or {})


class LoaderConfig(ForwardSection):
    """DataLoader runtime settings; extra keys forward directly to `torch.utils.data.DataLoader`."""

    owned: ClassVar[Mapping[str, str]] = {
        "dataset": "data.source / data.inputs",
        "collate_fn": "the framework batch collator",
    }
    settled: ClassVar[Mapping[str, str]] = {
        "shuffle": "training shuffles unless a sampler is declared; evaluation preserves order",
        "batch_sampler": "use data.loader.sampler with batch_size instead",
    }

    batch_size: int = Field(default=32, ge=1, description="Number of samples per mini-batch.")
    num_workers: int = Field(default=4, ge=0, description="Subprocess worker count for data loading.")
    pin_memory: bool = Field(default=True, description="Copy tensors into pinned host memory before GPU transfer.")
    persistent_workers: bool = Field(default=False, description="Keep worker processes alive between epochs.")
    sampler: ComponentConfig | None = Field(default=None, description="Optional custom sampler component.")

    def dataloader_kwargs(self) -> dict[str, Any]:
        """All DataLoader keyword arguments excluding `batch_size` and `sampler`."""
        return {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
            **self.params(),
        }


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


class TrainingConfig(ForwardSection):
    """Optimizer, scheduler, and trainer settings; extra keys forward to `lightning.Trainer`."""

    owned: ClassVar[Mapping[str, str]] = {
        "default_root_dir": "run.output_dir",
        "callbacks": "top-level callbacks",
        "logger": "top-level tracking",
    }

    optimizer: ComponentConfig = Field(description="Optimizer component (`_target_` and optimizer kwargs).")
    scheduler: SchedulerConfig | None = Field(default=None, description="Optional LR scheduler component.")
    max_epochs: int = Field(default=10, ge=1, description="Maximum training epochs.")
    precision: Precision = Field(default="32-true", description="Trainer numerical precision string.")
    accelerator: Accelerator = Field(default="auto", description="Compute accelerator ('auto', 'cpu', 'gpu', 'mps').")
    devices: int | list[int] | str = Field(default="auto", description="Device count, IDs, or 'auto'.")
    gradient_clip_val: float | None = Field(default=None, gt=0.0, description="Gradient clipping norm threshold.")
    accumulate_grad_batches: int = Field(default=1, ge=1, description="Gradient accumulation steps.")

    def trainer_kwargs(self) -> dict[str, Any]:
        """All Trainer keyword arguments excluding optimizer, scheduler, and framework-owned keys."""
        kwargs: dict[str, Any] = {
            "max_epochs": self.max_epochs,
            "precision": self.precision,
            "accelerator": self.accelerator,
            "devices": self.devices,
            "gradient_clip_val": self.gradient_clip_val,
            "accumulate_grad_batches": self.accumulate_grad_batches,
            **self.params(),
        }
        kwargs.setdefault("enable_progress_bar", False)
        kwargs.setdefault("enable_model_summary", False)
        return kwargs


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


def _iter_component_slots(config: ExperimentConfig) -> list[tuple[str, Category, ComponentConfig]]:
    slots: list[tuple[str, Category, ComponentConfig]] = [
        ("data.source", Category.SOURCES, config.data.source),
        ("model.backbone", Category.BACKBONES, config.model.backbone),
        ("training.optimizer", Category.OPTIMIZERS, config.training.optimizer),
    ]
    if config.data.split is not None:
        slots.append(("data.split", Category.SPLITS, config.data.split))
    if config.data.loader.sampler is not None:
        slots.append(("data.loader.sampler", Category.SAMPLERS, config.data.loader.sampler))
    if config.training.scheduler is not None:
        slots.append(("training.scheduler", Category.SCHEDULERS, config.training.scheduler))

    slots.extend((f"data.inputs.{name}", Category.INPUTS, comp) for name, comp in config.data.inputs.items())

    for input_name, transforms_cfg in config.transforms.items():
        for split_name, steps in (
            ("train", transforms_cfg.train),
            ("val", transforms_cfg.val),
            ("test", transforms_cfg.test or ()),
        ):
            slots.extend(
                (f"transforms.{input_name}.{split_name}[{idx}]", Category.TRANSFORMS, comp)
                for idx, comp in enumerate(steps)
            )

    for task_name, task_cfg in config.tasks.items():
        slots.append((f"tasks.{task_name}", Category.TASKS, task_cfg))
        if task_cfg.target_encoder is not None:
            slots.append((f"tasks.{task_name}.target_encoder", Category.TARGETS, task_cfg.target_encoder))
        if task_cfg.head is not None:
            slots.append((f"tasks.{task_name}.head", Category.HEADS, task_cfg.head))
        if task_cfg.loss is not None:
            slots.append((f"tasks.{task_name}.loss", Category.LOSSES, task_cfg.loss))
        slots.extend(
            (f"tasks.{task_name}.metrics.{m_name}", Category.METRICS, m_cfg)
            for m_name, m_cfg in task_cfg.metrics.items()
        )

    for section_category, mapping in (
        (Category.CALLBACKS, config.callbacks),
        (Category.TRACKING, config.tracking),
        (Category.EXPORT, config.export),
    ):
        slots.extend((f"{section_category}.{name}", section_category, comp) for name, comp in mapping.items())

    return slots


def validate_experiment_components(
    config: ExperimentConfig,
    catalog: ComponentCatalog = CATALOG,
    *,
    injected_by_category: Mapping[str, Collection[str]] | None = None,
) -> None:
    """Resolve and signature-check declared components against loaded registries or dotted paths."""
    known = set(catalog.categories())
    overrides = injected_by_category or {}
    for section, category, comp in _iter_component_slots(config):
        reg: Registry[Any] | None = catalog.registry(category) if category in known else None
        injected = set(reg.injected_params) if reg is not None else set()
        injected.update(overrides.get(category, ()))
        validate_component(comp, reg, section=section, injected=injected)
