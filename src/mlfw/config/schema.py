"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError, model_validator

from mlfw.config.instantiate import ComponentConfig, validate_component
from mlfw.config.loader import load_raw_config
from mlfw.core.errors import ConfigError
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry
from mlfw.core.taxonomy import Category

PRUNE_NULL_SECTIONS: tuple[str, ...] = (Category.CALLBACKS, Category.EXPORT, Category.TRACKING)


class RunConfig(BaseModel):
    """Run identity, reproducibility, and output paths."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="experiment", description="Human-readable experiment run name.")
    seed: int = Field(default=42, description="Random seed for Python, NumPy, and PyTorch.")
    output_dir: Path = Field(default=Path("outputs/experiment"), description="Directory for checkpoints and logs.")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Minimum console and file logging verbosity.",
    )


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
    sampler: ComponentConfig | None = Field(default=None, description="Optional custom sampler component.")

    def dataloader_kwargs(self) -> dict[str, Any]:
        """All DataLoader keyword arguments (excluding `sampler`, which is built separately)."""
        return {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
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
        description="Named input streams.",
    )
    aux: dict[str, ComponentConfig] = Field(
        default_factory=dict,
        description="Optional transform-only auxiliary inputs (e.g. ROI masks or scalars), dropped before batching.",
    )
    loader: LoaderConfig = Field(default_factory=LoaderConfig, description="PyTorch DataLoader settings.")
    max_samples: (
        Annotated[StrictInt, Field(ge=1)] | Annotated[StrictFloat, Field(gt=0.0, le=1.0, allow_inf_nan=False)] | None
    ) = Field(
        default=None,
        description="Optional per-split cap for debug runs: integer row count (>= 1) or fraction in (0.0, 1.0].",
    )


type StageTransforms = ComponentConfig | list[ComponentConfig]


class TransformsConfig(BaseModel):
    """Explicit sample transform pipelines per split."""

    model_config = ConfigDict(extra="forbid")

    train: StageTransforms | None = Field(default=None, description="Sample transform(s) applied on train.")
    val: StageTransforms | None = Field(default=None, description="Sample transform(s) applied on val.")
    test: StageTransforms | None = Field(
        default=None,
        description="Sample transform(s) applied on test (use `${transforms.val}` to reuse val).",
    )


class ModelConfig(ComponentConfig):
    """Family options are forwarded to the native library factory."""

    features: dict[str, str] = Field(default_factory=dict)
    input_name: str | None = None
    projection: ComponentConfig | None = None


class HeadConfig(ComponentConfig):
    """The source feature and published activations belong to model assembly."""

    source: str | None = None
    in_features: int | None = Field(default=None, gt=0, strict=True)
    features: dict[str, str] = Field(default_factory=dict)


class TaskConfig(ComponentConfig):
    """Per-task objective, target encoder, model head, and evaluation components."""

    target_encoder: ComponentConfig | None = Field(
        default=None,
        description="Target encoder component; null for self-supervised tasks.",
    )
    weight: float = Field(default=1.0, ge=0.0, description="Scalar loss weight in multi-task summation.")
    lr: float | None = Field(default=None, gt=0.0, description="Optional per-task learning rate override.")
    head: HeadConfig | None = Field(default=None, description="Optional task head override.")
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

    def trainer_kwargs(self) -> dict[str, Any]:
        """All Trainer keyword arguments excluding optimizer, scheduler, and framework-owned keys."""
        kwargs: dict[str, Any] = {"max_epochs": self.max_epochs, **self.params()}
        kwargs.setdefault("enable_progress_bar", False)
        kwargs.setdefault("enable_model_summary", False)
        return kwargs


class ExperimentConfig(BaseModel):
    """Top-level validated experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    run: RunConfig = Field(default_factory=RunConfig, description="Run identity and logging settings.")
    data: DataConfig = Field(description="Dataset source, inputs, split, and loader settings.")
    transforms: TransformsConfig = Field(
        default_factory=TransformsConfig,
        description="Per-split sample transform pipelines.",
    )
    model: ModelConfig = Field(description="Model family and native constructor options.")
    tasks: dict[str, TaskConfig] = Field(min_length=1, description="Named training tasks.")
    training: TrainingConfig = Field(description="Optimizer, scheduler, and trainer loop settings.")
    callbacks: dict[str, ComponentConfig] = Field(default_factory=dict, description="Optional trainer callbacks.")
    tracking: dict[str, ComponentConfig] = Field(default_factory=dict, description="Experiment tracking backends.")
    export: dict[str, ComponentConfig] = Field(default_factory=dict, description="Model export targets.")


def format_config_yaml(config: ExperimentConfig) -> str:
    """Render a validated `ExperimentConfig` as compact YAML (`default_flow_style=None`)."""
    rendered = yaml.safe_dump(
        config.model_dump(mode="json", by_alias=True),
        default_flow_style=None,
        sort_keys=False,
        allow_unicode=True,
    )
    return str(rendered)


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


def _iter_transform_slots(transforms: TransformsConfig) -> list[tuple[str, Category, ComponentConfig]]:
    slots: list[tuple[str, Category, ComponentConfig]] = []
    for split_name, declared in (
        ("train", transforms.train),
        ("val", transforms.val),
        ("test", transforms.test),
    ):
        if declared is None:
            continue
        if isinstance(declared, ComponentConfig):
            slots.append((f"transforms.{split_name}", Category.TRANSFORMS, declared))
        else:
            slots.extend(
                (f"transforms.{split_name}[{idx}]", Category.TRANSFORMS, comp) for idx, comp in enumerate(declared)
            )
    return slots


def _iter_component_slots(config: ExperimentConfig) -> list[tuple[str, Category, ComponentConfig]]:
    slots: list[tuple[str, Category, ComponentConfig]] = [
        ("data.source", Category.SOURCES, config.data.source),
        ("model", Category.MODELS, config.model),
        ("training.optimizer", Category.OPTIMIZERS, config.training.optimizer),
    ]
    if config.model.projection is not None:
        slots.append(("model.projection", Category.PROJECTIONS, config.model.projection))
    if config.data.split is not None:
        slots.append(("data.split", Category.SPLITS, config.data.split))
    if config.data.loader.sampler is not None:
        slots.append(("data.loader.sampler", Category.SAMPLERS, config.data.loader.sampler))
    if config.training.scheduler is not None:
        slots.append(("training.scheduler", Category.SCHEDULERS, config.training.scheduler))

    slots.extend((f"data.inputs.{name}", Category.INPUTS, comp) for name, comp in config.data.inputs.items())
    slots.extend((f"data.aux.{name}", Category.INPUTS, comp) for name, comp in config.data.aux.items())
    slots.extend(_iter_transform_slots(config.transforms))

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
