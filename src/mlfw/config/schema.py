"""Typed Pydantic v2 experiment configuration schemas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from mlfw.core.entities import normalize_input_names
from mlfw.core.taxonomy import Stage


class ComponentConfig(BaseModel):
    """Uniform component declaration using `_target_` (registry name or dotted Python path)."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    target: str = Field(alias="_target_", min_length=1)

    @field_validator("target")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Component '_target_' cannot be empty or whitespace.")
        return cleaned

    def extra_kwargs(self) -> dict[str, Any]:
        """Constructor keywords left after the schema consumes its declared fields."""
        return dict(self.model_extra or {})


DEFAULT_RUN_PROJECT = "default"
DEFAULT_RUNS_ROOT = "runs"


def _default_output_dir(data: dict[str, Any]) -> Path:
    return Path(DEFAULT_RUNS_ROOT) / str(data["project"]) / str(data["name"])


class RunConfig(BaseModel):
    """Run identity, reproducibility, and output paths."""

    model_config = ConfigDict(extra="forbid")

    project: str = Field(
        default=DEFAULT_RUN_PROJECT,
        min_length=1,
        description="Project name used for default output directory layout and tracking.",
    )
    name: str = Field(
        min_length=1,
        description="Experiment run name (e.g. 'resnet18' or '${now:%Y-%m-%d}/${now:%H-%M-%S}').",
    )
    seed: StrictInt = Field(default=42, description="Random seed for Python, NumPy, and PyTorch.")
    output_dir: Path = Field(
        default_factory=_default_output_dir,
        description="Directory for checkpoints and logs (defaults to `runs/<project>/<name>`).",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Minimum console and file logging verbosity.",
    )
    checkpoint: Path | None = Field(
        default=None,
        description="Optional checkpoint path to initialize model weights before training.",
    )
    allow_missing: tuple[str, ...] = Field(
        default=(),
        description="Model submodule paths allowed to stay freshly initialized when loading run.checkpoint.",
    )
    resume: Path | None = Field(
        default=None,
        description="Optional full Lightning checkpoint path to resume training state.",
    )
    test: StrictBool = Field(
        default=True,
        description="Whether to evaluate the test split automatically after training.",
    )

    @field_validator("project", "name")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Value cannot be empty or whitespace.")
        return cleaned

    @field_validator("allow_missing", mode="before")
    @classmethod
    def _validate_allow_missing(cls, value: Any) -> Any:
        if value is None:
            return ()
        return normalize_input_names(value, field="run.allow_missing", allow_empty=True)

    @model_validator(mode="after")
    def _validate_checkpoint_options(self) -> Self:
        if self.checkpoint is not None and self.resume is not None:
            raise ValueError("Specify either run.checkpoint or run.resume, not both.")
        if self.allow_missing and self.checkpoint is None:
            raise ValueError("run.allow_missing requires run.checkpoint.")
        return self


class ForwardSection(BaseModel):
    """Schema section forwarding unknown keys verbatim while blocking framework-reserved keys."""

    model_config = ConfigDict(extra="allow")

    reserved_keys: ClassVar[Mapping[str, str]] = {}

    @model_validator(mode="after")
    def _reject_reserved_extra_keys(self) -> Self:
        extras = self.extra_kwargs()
        for key, reason in self.reserved_keys.items():
            if key in extras:
                raise ValueError(f"Key '{key}' is managed by the framework ({reason}).")
        return self

    def extra_kwargs(self) -> dict[str, Any]:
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

    batch_size: StrictInt = Field(default=32, ge=1, description="Number of samples per mini-batch.")
    num_workers: StrictInt = Field(default=4, ge=0, description="Subprocess worker count for data loading.")
    pin_memory: StrictBool = Field(default=True, description="Pin host memory before GPU transfer.")
    drop_last: StrictBool = Field(default=False, description="Drop the last incomplete batch during training only.")
    sampler: ComponentConfig | None = Field(default=None, description="Optional custom sampler component.")

    def dataloader_kwargs(self) -> dict[str, Any]:
        """All DataLoader keyword arguments (excluding `sampler`, which is built separately)."""
        return {
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "drop_last": self.drop_last,
            **self.extra_kwargs(),
        }


class CacheConfig(BaseModel):
    """Read-only mmap file cache settings for sharing images or masks across DataLoader workers."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["bytes", "decoded"] = Field(
        description="Cache payload mode: 'bytes' (raw file bytes) or 'decoded' (pixel arrays).",
    )
    max_gib: StrictFloat = Field(
        default=4.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Per-node upper bound in GiB for cache files including their binary index.",
    )
    workers: StrictInt = Field(default=8, ge=1, description="Reader thread count used during warming.")
    splits: tuple[Stage, ...] = Field(
        default=(Stage.TRAIN, Stage.VAL),
        min_length=1,
        description="Ordered splits defining cache warming priority.",
    )
    dir: Path | None = Field(
        default=None,
        description="Optional directory for the temporary mmap file (e.g. /dev/shm on Linux).",
    )

    @field_validator("splits")
    @classmethod
    def _validate_unique_splits(cls, value: tuple[Stage, ...]) -> tuple[Stage, ...]:
        if len(set(value)) != len(value):
            raise ValueError(f"data.cache.splits must not contain duplicates, got {list(value)}.")
        return value

    @field_validator("dir", mode="before")
    @classmethod
    def _validate_dir(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("data.cache.dir cannot be empty or whitespace.")
        return value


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
    cache: CacheConfig | None = Field(
        default=None,
        description="Optional read-only mmap file cache for training splits.",
    )


type StageTransforms = ComponentConfig | list[ComponentConfig]


class BatchTransformConfig(ComponentConfig):
    """Training-only batch transform declaration with optional epoch cutoff."""

    until: (
        Annotated[StrictInt, Field(ge=1)] | Annotated[StrictFloat, Field(gt=0.0, lt=1.0, allow_inf_nan=False)] | None
    ) = Field(
        default=None,
        description=(
            "Optional training cutoff: integer >= 1 runs for that many epochs (0..N-1), "
            "float in (0, 1) runs for that fraction of training.max_epochs."
        ),
    )


class TransformsConfig(BaseModel):
    """Explicit sample transform pipelines per split and optional training batch transform."""

    model_config = ConfigDict(extra="forbid")

    train: StageTransforms | None = Field(default=None, description="Sample transform(s) applied on train.")
    val: StageTransforms | None = Field(default=None, description="Sample transform(s) applied on val.")
    test: StageTransforms | None = Field(
        default=None,
        description="Sample transform(s) applied on test (use `${transforms.val}` to reuse val).",
    )
    batch: BatchTransformConfig | None = Field(
        default=None,
        description="Optional training-only batch transform applied after device transfer (e.g. MixUp, CutMix).",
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
    adapter: ComponentConfig | None = Field(
        default=None,
        description="Optional parameter-efficient adapter (e.g. LoRA) attached to a model submodule.",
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

    loss_weight: StrictFloat = Field(
        default=1.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Nonnegative scalar weight applied to this loss term in CompositeLoss.",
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
    lr: StrictFloat | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional per-task learning rate for this task's head and loss parameters "
            "(optimizer group LR and OneCycleLR peak; shared backbone/decoder/projection keep training.optimizer.lr)."
        ),
    )
    head: HeadConfig | None = Field(default=None, description="Optional task head override.")
    loss: ComponentConfig | dict[str, LossTermConfig] | None = Field(
        default=None,
        description="Optional single loss component or named mapping of loss terms with loss_weight.",
    )
    metrics: dict[str, MetricConfig] = Field(
        default_factory=dict,
        description="Named metric components evaluated for this task.",
    )

    @field_validator("metrics", mode="before")
    @classmethod
    def _normalize_metrics(cls, value: Any) -> Any:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return {name: metric for name, metric in value.items() if metric is not None}
        return value

    export: str | None = Field(
        default=None,
        description=(
            "Optional export output mode override (e.g. 'raw', 'softmax', 'sigmoid', 'expected', 'normalize'; "
            "run 'mlfw inspect tasks <name>' for supported modes)."
        ),
    )

    @field_validator("export")
    @classmethod
    def _validate_export(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Task 'export' cannot be empty or whitespace.")
        return cleaned

    @field_validator("loss", mode="before")
    @classmethod
    def _validate_loss(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and not value:
            raise ValueError("Task 'loss' mapping cannot be empty.")
        return value

    @field_validator("loss", mode="after")
    @classmethod
    def _validate_loss_weights(
        cls,
        value: ComponentConfig | dict[str, LossTermConfig] | None,
    ) -> ComponentConfig | dict[str, LossTermConfig] | None:
        if isinstance(value, dict) and not any(term.loss_weight > 0.0 for term in value.values()):
            raise ValueError("Task 'loss' mapping requires at least one term with positive loss_weight.")
        return value


class TeacherConfig(BaseModel):
    """Teacher restored from a saved experiment or supplied as a pretrained backbone."""

    model_config = ConfigDict(extra="forbid")

    config: Path | None = Field(default=None, description="Saved teacher experiment YAML.")
    checkpoint: Path | None = Field(default=None, description="Checkpoint from the same teacher experiment.")
    model: ModelConfig | None = Field(default=None, description="Pretrained model for feature distillation.")

    @field_validator("config", "checkpoint", mode="before")
    @classmethod
    def _validate_path(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            raise ValueError("Teacher file path cannot be blank.")
        return value

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if self.model is None:
            if self.config is None or self.checkpoint is None:
                raise ValueError("Provide both 'config' and 'checkpoint' or a pretrained 'model'.")
        elif self.config is not None or self.checkpoint is not None:
            raise ValueError("Teacher 'model' cannot be combined with 'config' or 'checkpoint'.")
        return self


class TensorSourceConfig(BaseModel):
    """One raw task output or model feature."""

    model_config = ConfigDict(extra="forbid")

    task: str | None = Field(default=None, pattern=r"\S", description="Name from tasks for the raw head output.")
    feature: str | None = Field(default=None, pattern=r"\S", description="Native feature or alias from model.features.")

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if sum(source is not None for source in (self.task, self.feature)) != 1:
            raise ValueError("Select exactly one of 'task' or 'feature'.")
        return self


class DistillationTermConfig(BaseModel):
    """A weighted comparison between one student tensor and one teacher tensor."""

    model_config = ConfigDict(extra="forbid")

    student: TensorSourceConfig
    teacher: TensorSourceConfig | None = Field(default=None, description="Defaults to the same source as student.")
    projection: ComponentConfig | None = Field(default=None, description="Training-only student feature projection.")
    loss: ComponentConfig = Field(description="Loss comparing the student tensor to the teacher tensor.")
    weight: StrictFloat = Field(default=1.0, gt=0.0, allow_inf_nan=False, description="Weight in the training loss.")


class DistillationConfig(BaseModel):
    """One teacher and named comparisons contributing to the training loss."""

    model_config = ConfigDict(extra="forbid")

    teacher: TeacherConfig
    terms: dict[str, DistillationTermConfig] = Field(min_length=1, description="Named distillation terms.")

    @field_validator("terms")
    @classmethod
    def _validate_term_names(cls, terms: dict[str, DistillationTermConfig]) -> dict[str, DistillationTermConfig]:
        for name in terms:
            if not name.strip() or "." in name or "/" in name or name == "loss":
                raise ValueError(f"Invalid or reserved distillation term name {name!r}.")
        return terms


class SchedulerConfig(ComponentConfig):
    """LR scheduler component plus Lightning stepping schedule metadata."""

    interval: Literal["epoch", "step"] = Field(
        default="epoch",
        description="Scheduler step interval ('epoch' or 'step').",
    )
    frequency: StrictInt = Field(
        default=1,
        ge=1,
        description="How many epochs pass between scheduler steps (must be 1 when interval is 'step').",
    )
    monitor: str | None = Field(
        default=None,
        description="Metric name monitored by plateau schedulers (e.g. 'val/loss').",
    )

    @model_validator(mode="after")
    def _validate_step_frequency(self) -> Self:
        if self.interval == "step" and self.frequency != 1:
            raise ValueError(
                f"Scheduler 'frequency' must be 1 when interval is 'step' (got {self.frequency}); "
                "use the scheduler's own step parameters instead."
            )
        return self


class ProfilerConfig(ForwardSection):
    """Lightning Trainer profiler settings; extra keys forward to the selected profiler."""

    kind: Literal["simple", "advanced", "pytorch"] = Field(
        description="Lightning profiler backend: 'simple', 'advanced', or 'pytorch'.",
    )
    dirpath: Path | None = Field(
        default=None,
        description="Directory for profiler reports and traces (defaults to `<run.output_dir>/profiler`).",
    )
    filename: str | None = Field(
        default="profile",
        description="Base report filename (set to null to emit the text report into logs instead of a file).",
    )

    @field_validator("dirpath", "filename", mode="before")
    @classmethod
    def _reject_blank_output_option(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("Profiler path option cannot be empty or whitespace.")
            return cleaned
        return value


class TrainingConfig(ForwardSection):
    """Optimizer, scheduler, and trainer settings; extra keys forward to `lightning.Trainer`."""

    reserved_keys: ClassVar[Mapping[str, str]] = {
        "default_root_dir": "configured via run.output_dir",
        "callbacks": "configured via top-level callbacks",
        "logger": "configured via top-level tracking",
    }

    optimizer: ComponentConfig = Field(description="Optimizer component (`_target_` and optimizer kwargs).")
    scheduler: SchedulerConfig | None = Field(default=None, description="Optional LR scheduler component.")
    max_epochs: StrictInt = Field(default=10, ge=1, description="Maximum training epochs.")
    channels_last: StrictBool = Field(
        default=False,
        description=(
            "Convert 2D convolution weights and image inputs to channels_last (NHWC) memory format "
            "(input shapes stay [B, C, H, W]; compare epoch time on your model before enabling)."
        ),
    )
    train_metrics: StrictBool = Field(
        default=True,
        description="Evaluate task TorchMetrics during training batches (train/loss always logs; val/test unaffected).",
    )
    compile: StrictBool = Field(
        default=False,
        description="Compile the student model in-place with model.compile() for faster steady-state training.",
    )
    profiler: ProfilerConfig | None = Field(
        default=None,
        description="Optional Lightning profiler configuration used during `mlfw train`.",
    )

    @field_validator("profiler", mode="before")
    @classmethod
    def _normalize_profiler(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("training.profiler cannot be empty or whitespace.")
            return {"kind": cleaned}
        return value

    def trainer_kwargs(self) -> dict[str, Any]:
        """All Trainer keyword arguments excluding optimizer, scheduler, and framework-owned keys."""
        kwargs: dict[str, Any] = {"max_epochs": self.max_epochs, **self.extra_kwargs()}
        kwargs.setdefault("enable_progress_bar", False)
        kwargs.setdefault("enable_model_summary", False)
        return kwargs


class ExperimentConfig(BaseModel):
    """Top-level validated experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    run: RunConfig = Field(description="Run identity, output directory, and logging settings.")
    data: DataConfig = Field(description="Dataset source, inputs, split, and loader settings.")
    transforms: TransformsConfig = Field(
        default_factory=TransformsConfig,
        description="Per-split sample transform pipelines.",
    )
    model: ModelConfig = Field(description="Model family and native constructor options.")
    tasks: dict[str, TaskConfig] = Field(min_length=1, description="Named training tasks.")
    distillation: DistillationConfig | None = Field(default=None, description="Optional teacher supervision in fit.")
    training: TrainingConfig = Field(description="Optimizer, scheduler, and trainer loop settings.")
    callbacks: dict[str, ComponentConfig] = Field(default_factory=dict, description="Optional trainer callbacks.")
    tracking: dict[str, ComponentConfig] = Field(default_factory=dict, description="Experiment tracking backends.")
    export: dict[str, ComponentConfig] = Field(default_factory=dict, description="Model export targets.")
