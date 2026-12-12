"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

import yaml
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

from mlfw.config.instantiate import ComponentConfig, validate_component
from mlfw.config.loader import load_raw_config
from mlfw.core.entities import normalize_input_names
from mlfw.core.errors import ConfigError
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry
from mlfw.core.taxonomy import Category, Stage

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
    """Schema section forwarding unknown keys verbatim while blocking framework-reserved keys."""

    model_config = ConfigDict(extra="allow")

    reserved_keys: ClassVar[Mapping[str, str]] = {}

    @model_validator(mode="after")
    def _reject_reserved_extra_keys(self) -> Self:
        extras = self.params()
        for key, reason in self.reserved_keys.items():
            if key in extras:
                raise ValueError(f"Key '{key}' is managed by the framework ({reason}).")
        return self

    def params(self) -> dict[str, Any]:
        """Extra keyword arguments forwarded directly to the underlying library constructor."""
        return dict(self.model_extra or {})


class LoaderConfig(ForwardSection):
    """DataLoader runtime settings; extra keys forward directly to `torch.utils.data.DataLoader`."""

    reserved_keys: ClassVar[Mapping[str, str]] = {
        "dataset": "configured via data.source and data.inputs",
        "collate_fn": "managed by the framework batch collator",
        "shuffle": "training shuffles unless a sampler is declared; evaluation preserves order",
        "batch_sampler": "use data.loader.sampler with batch_size instead",
    }

    batch_size: int = Field(default=32, ge=1, description="Number of samples per mini-batch.")
    num_workers: int = Field(default=4, ge=0, description="Subprocess worker count for data loading.")
    pin_memory: bool = Field(default=True, description="Copy tensors into pinned host memory before GPU transfer.")
    drop_last: StrictBool = Field(default=False, description="Drop the last incomplete batch during training only.")
    sampler: ComponentConfig | None = Field(default=None, description="Optional custom sampler component.")

    def dataloader_kwargs(self) -> dict[str, Any]:
        """All DataLoader keyword arguments (excluding `sampler`, which is built separately)."""
        return {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "drop_last": self.drop_last,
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
    """Model declaration with extra options forwarded to the underlying model constructor."""

    model_config = ConfigDict(validate_assignment=True)

    features: dict[str, str] = Field(
        default_factory=dict,
        description="Named intermediate module hooks (`feature_name -> module.path`).",
    )
    inputs: str | Sequence[str] | None = Field(
        default=None,
        description="One image key or an ordered sequence of keys. Omit to use the only image input.",
    )
    projection: ComponentConfig | None = Field(
        default=None,
        description="Optional shared projection (`pooled -> embedding`) component.",
    )

    @model_validator(mode="before")
    @classmethod
    def _validate_inputs(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        for key in ("input_name", "input_names"):
            if key in data:
                raise ValueError(f"model.{key} was removed. Use model.inputs instead.")
        if data.get("inputs") is not None:
            normalize_input_names(data["inputs"], field="model.inputs")
        return data

    @property
    def grouped_inputs(self) -> Sequence[str] | None:
        """Only multiple selected keys form an ordered group, regardless of YAML spelling."""
        if self.inputs is None or isinstance(self.inputs, str) or len(self.inputs) < 2:
            return None
        return self.inputs


class HeadConfig(ComponentConfig):
    """Task prediction head declaration, source feature routing, and optional head hooks."""

    source: str | None = Field(
        default=None,
        description="Model feature key feeding this head (defaults to 'embedding' or 'decoder').",
    )
    in_features: int | None = Field(
        default=None,
        gt=0,
        strict=True,
        description="Optional explicit input channel count (skips probing for hooked or untyped features).",
    )
    features: dict[str, str] = Field(
        default_factory=dict,
        description="Named intermediate head hooks (`feature_name -> submodule.path`).",
    )


class LossTermConfig(ComponentConfig):
    """Named loss term inside a multi-loss task declaration."""

    loss_weight: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Positive scalar weight applied to this loss term in CompositeLoss.",
    )


class MetricConfig(ComponentConfig):
    """Metric component declaration with optional task metric view selection."""

    view: str | None = Field(
        default=None,
        description="Optional named metric view declared by the task (e.g. 'bins').",
    )

    @field_validator("view")
    @classmethod
    def _validate_view(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Metric 'view' cannot be empty or whitespace.")
        return cleaned


class TaskConfig(ComponentConfig):
    """Per-task definition, target encoder, model head, loss(es), and evaluation metrics."""

    target_encoder: ComponentConfig | None = Field(
        default=None,
        description="Target encoder component; null for self-supervised tasks.",
    )
    weight: StrictFloat = Field(
        default=1.0, ge=0.0, allow_inf_nan=False, description="Scalar loss weight in multi-task summation."
    )
    lr: float | None = Field(default=None, gt=0.0, description="Optional per-task learning rate override.")
    head: HeadConfig | None = Field(default=None, description="Optional task head override.")
    loss: ComponentConfig | dict[str, LossTermConfig] | None = Field(
        default=None,
        description="Optional single loss component or named mapping of loss terms with loss_weight.",
    )
    metrics: dict[str, MetricConfig] = Field(
        default_factory=dict,
        description="Named metric components evaluated for this task.",
    )

    @field_validator("loss", mode="before")
    @classmethod
    def _parse_loss(cls, value: Any) -> Any:
        if value is None or isinstance(value, ComponentConfig):
            return value
        if isinstance(value, Mapping):
            if "_target_" in value or "target" in value:
                return ComponentConfig.model_validate(value)
            if not value:
                raise ValueError("Task 'loss' mapping cannot be empty.")
            return {
                name: term if isinstance(term, LossTermConfig) else LossTermConfig.model_validate(term)
                for name, term in value.items()
            }
        return value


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

    reserved_keys: ClassVar[Mapping[str, str]] = {
        "default_root_dir": "configured via run.output_dir",
        "callbacks": "configured via top-level callbacks",
        "logger": "configured via top-level tracking",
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
    for stage in Stage:
        declared = getattr(transforms, stage)
        if declared is None:
            continue
        if isinstance(declared, ComponentConfig):
            slots.append((f"transforms.{stage}", Category.TRANSFORMS, declared))
        else:
            slots.extend(
                (f"transforms.{stage}[{index}]", Category.TRANSFORMS, component)
                for index, component in enumerate(declared)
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

    slots.extend((f"data.inputs.{name}", Category.INPUTS, component) for name, component in config.data.inputs.items())
    slots.extend((f"data.aux.{name}", Category.INPUTS, component) for name, component in config.data.aux.items())
    slots.extend(_iter_transform_slots(config.transforms))

    for task_name, task_config in config.tasks.items():
        slots.append((f"tasks.{task_name}", Category.TASKS, task_config))
        if task_config.target_encoder is not None:
            slots.append((f"tasks.{task_name}.target_encoder", Category.TARGETS, task_config.target_encoder))
        if task_config.head is not None:
            slots.append((f"tasks.{task_name}.head", Category.HEADS, task_config.head))
        if isinstance(task_config.loss, ComponentConfig):
            slots.append((f"tasks.{task_name}.loss", Category.LOSSES, task_config.loss))
        elif isinstance(task_config.loss, dict):
            slots.extend(
                (f"tasks.{task_name}.loss.{term_name}", Category.LOSSES, term_config)
                for term_name, term_config in task_config.loss.items()
            )
        slots.extend(
            (f"tasks.{task_name}.metrics.{metric_name}", Category.METRICS, metric_config)
            for metric_name, metric_config in task_config.metrics.items()
        )

    for section_category, mapping in (
        (Category.CALLBACKS, config.callbacks),
        (Category.TRACKING, config.tracking),
        (Category.EXPORT, config.export),
    ):
        slots.extend((f"{section_category}.{name}", section_category, component) for name, component in mapping.items())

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
    for section, category, component in _iter_component_slots(config):
        registry: Registry[Any] | None = catalog.registry(category) if category in known else None
        injected = set(registry.injected_params) if registry is not None else set()
        injected.update(overrides.get(category, ()))
        validate_component(component, registry, section=section, injected=injected)
