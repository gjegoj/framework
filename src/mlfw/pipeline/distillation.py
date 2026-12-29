"""Assemble the training-only teacher, tensor pairs, distances and student projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from mlfw.config import (
    DistillationTermConfig,
    ExperimentConfig,
    ModelConfig,
    TeacherConfig,
    TensorSourceConfig,
    instantiate,
    load_config,
    resolve_callable,
    validate_distillation_components,
)
from mlfw.core import (
    Category,
    ComponentCatalog,
    ConfigError,
    Layout,
    ModelOutput,
    TargetEncoder,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import CosineDistanceLoss, LogitKLLoss, validate_distillation_loss
from mlfw.models import FeatureKey, Head, ImageModel, Model, SmpModel, TimmModel, enable_channels_last, load_weights
from mlfw.pipeline.data import InputGrouping
from mlfw.pipeline.models import attach_adapter, build_backbone, build_model, probe_mode
from mlfw.pipeline.tasks import build_task_shell, instantiate_module
from mlfw.tasks import BinnedRegressionTask, MetricLearningTask, RegressionTask, Task
from mlfw.training import Distillation, DistillationTerm, TrainingData

_RESERVED_MODULE_NAMES: frozenset[str] = frozenset(dir(nn.ModuleDict()))
_LOGIT_MODES = ("binary", "multiclass", "multilabel")


def validate_distillation(config: ExperimentConfig, catalog: ComponentCatalog) -> None:
    """Check training-only references and declarations before reading any data or weights."""
    kd = config.distillation
    if kd is None:
        return
    validate_distillation_components(config, catalog)
    inline = kd.teacher.model
    uninitialized_decoder = _validate_pretrained(inline, catalog) if inline is not None else False
    for name, term in kd.terms.items():
        path = f"distillation.terms.{name}"
        if name in _RESERVED_MODULE_NAMES:
            raise ConfigError(f"{path}: reserved PyTorch module name. Rename the term.")
        source = term.student
        if source.task is not None:
            _require_name(source.task, config.tasks, f"{path}.student.task")
        if inline is not None:
            teacher = term.teacher or source
            if teacher.feature is None:
                raise ConfigError(f"{path}.teacher: a pretrained backbone only provides model features.")
            if (
                uninitialized_decoder
                and teacher.feature == FeatureKey.DECODER
                and teacher.feature not in inline.features
            ):
                raise ConfigError(f"{path}.teacher.feature: decoder requires a trained teacher checkpoint.")


def _has_nonblank_path(value: Any) -> bool:
    return isinstance(value, (str, Path)) and bool(str(value).strip())


def _validate_pretrained(config: ModelConfig, catalog: ComponentCatalog) -> bool:
    """Check inline teacher weights; return True when an SMP decoder has no checkpoint weights."""
    path = "distillation.teacher.model"
    if config.grouped_inputs:
        raise ConfigError(f"{path}.inputs: distillation requires one image input.")
    constructor = resolve_callable(config, catalog.lookup(Category.MODELS))
    kwargs = config.extra_kwargs()
    has_checkpoint = _has_nonblank_path(kwargs.get("checkpoint_path"))
    if isinstance(constructor, type) and issubclass(constructor, TimmModel):
        if kwargs.get("pretrained") is not True and not has_checkpoint:
            raise ConfigError(f"{path} requires pretrained: true or checkpoint_path for timm.")
        return False
    if isinstance(constructor, type) and issubclass(constructor, SmpModel):
        weights = kwargs.get("encoder_weights")
        has_encoder_weights = isinstance(weights, str) and bool(weights.strip())
        if not has_encoder_weights and not has_checkpoint:
            raise ConfigError(f"{path} requires encoder_weights or checkpoint_path for smp.")
        if not has_checkpoint:
            for alias, module_path in config.features.items():
                if module_path.partition(".")[0] != "encoder":
                    raise ConfigError(
                        f"{path}.features.{alias}: expected a pretrained encoder layer, got '{module_path}'."
                    )
        return not has_checkpoint
    return False


def build_distillation(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    model: Model,
    tasks: Mapping[str, Task],
    data: TrainingData,
    grouping: InputGrouping,
) -> Distillation | None:
    """Build alignments before optimizer setup, reusing one example for all shape probes."""
    kd = config.distillation
    if kd is None:
        return None
    if grouping.is_grouped:
        raise ConfigError("distillation does not support grouped inputs or repeated views.")

    example = cache(data.example_inputs)
    student_sources = {name: term.student for name, term in kd.terms.items()}
    student = _resolve_sources("student", student_sources, model=model, tasks=tasks, example=example)
    teacher_model, teacher_tasks = _build_teacher(kd.teacher, catalog, data, grouping, example)
    if config.training.channels_last:
        enable_channels_last(teacher_model)
    if isinstance(model, ImageModel) and isinstance(teacher_model, ImageModel) and model.inputs != teacher_model.inputs:
        raise ConfigError(
            f"distillation requires matching image inputs, got {model.inputs} and {teacher_model.inputs}."
        )
    teacher_sources = {name: term.teacher or term.student for name, term in kd.terms.items()}
    teacher = _resolve_sources("teacher", teacher_sources, model=teacher_model, tasks=teacher_tasks, example=example)
    terms = {
        name: _build_term(f"distillation.terms.{name}", term, student[name], teacher[name], catalog)
        for name, term in sorted(kd.terms.items())
    }
    return Distillation(teacher=teacher_model, terms=terms)


def _build_teacher(
    teacher: TeacherConfig,
    catalog: ComponentCatalog,
    data: TrainingData,
    grouping: InputGrouping,
    example: Callable[[], Mapping[str, Any]],
) -> tuple[Model, dict[str, Task]]:
    """Construct only the architecture. A saved teacher never needs its original dataset or objectives."""
    inputs = data.dataset_info.inputs
    if teacher.model is not None:
        backbone = build_backbone(teacher.model, catalog, available_inputs=inputs, grouping=grouping)
        return backbone, {}

    assert teacher.config is not None and teacher.checkpoint is not None
    config = load_config(teacher.config)
    tasks: dict[str, Task] = {}
    for name, task in config.tasks.items():
        target = None
        if task.target_encoder is not None:
            encoder = instantiate(task.target_encoder, catalog.lookup(Category.TARGETS), name=name)
            if not isinstance(encoder, TargetEncoder):
                raise ConfigError(f"distillation.teacher.tasks.{name}: expected a TargetEncoder.")
            try:
                target = encoder.describe()
            except NotImplementedError as exc:
                raise ConfigError(f"distillation.teacher.tasks.{name}: cannot describe target without data.") from exc
            if not isinstance(target, TargetInfo) or target.name != name:
                raise ConfigError(f"distillation.teacher.tasks.{name}: expected TargetInfo for '{name}'.")
        tasks[name] = build_task_shell(name, task, catalog, target_info=target, grouping=grouping)
    model = build_model(
        config,
        catalog,
        available_inputs=inputs,
        example_inputs=example,
        task_outputs={name: task.output_info for name, task in tasks.items()},
        grouping=grouping,
        load_initial_weights=False,
    )
    attach_adapter(config.model.adapter, catalog, model)
    load_weights(model, teacher.checkpoint)
    return model, tasks


@dataclass(frozen=True, slots=True)
class _Source:
    """Assembly metadata. Only the name-based selector reaches the training module."""

    select: Callable[[ModelOutput], Tensor]
    info: TensorInfo
    spatial_size: tuple[int, ...]
    task: Task | None
    outputs_cosines: bool

    @property
    def is_representation(self) -> bool:
        return self.task is None or isinstance(self.task, MetricLearningTask)


def _output(task: str, result: ModelOutput) -> Tensor:
    return result.outputs[task]


def _feature(name: str, result: ModelOutput) -> Tensor:
    return result.features[name]


def _require_name(name: str, available: Mapping[str, object], path: str) -> None:
    if name not in available:
        raise ConfigError(f"{path}: unknown name '{name}'. Available: {sorted(map(str, available))}.")


def _resolve_sources(
    side: str,
    sources: Mapping[str, TensorSourceConfig],
    *,
    model: Model,
    tasks: Mapping[str, Task],
    example: Callable[[], Mapping[str, Any]],
) -> dict[str, _Source]:
    """Expose requested features and probe unknown shapes in a single forward call for this side."""
    features = model.available_features
    for name, source in sources.items():
        if source.feature is not None:
            _require_name(source.feature, features, f"distillation.terms.{name}.{side}.feature")
    extra = tuple(sorted({source.feature for source in sources.values() if source.feature is not None}))
    if extra:
        model.expose_features(extra)

    @cache
    def probe() -> ModelOutput:
        with probe_mode(model):
            result: ModelOutput = model(example())
        return result

    resolved: dict[str, _Source] = {}
    for name, source in sources.items():
        path = f"distillation.terms.{name}.{side}"
        task = None
        cosines = False
        info: TensorInfo | None
        if source.task is not None:
            _require_name(source.task, tasks, f"{path}.task")
            task = tasks[source.task]
            info = task.output_info
            cosines = getattr(model.heads[source.task], "outputs_cosines", False)
            select = partial(_output, source.task)
        else:
            assert source.feature is not None
            select = partial(_feature, source.feature)
            info = features[source.feature]

        if info is None:
            try:
                info = model.infer_feature_info(source.feature or path, select(probe()))
            except ConfigError as exc:
                raise ConfigError(f"{path}: {exc}") from exc
        if info.layout is Layout.TOKENS:
            raise ConfigError(f"{path}: token features are not supported. Use a pooled feature.")
        size = tuple(select(probe()).shape[2:]) if info.layout is Layout.SPATIAL else ()
        resolved[name] = _Source(select, info, size, task, cosines)
    return resolved


def _validate_pair(path: str, student: _Source, teacher: _Source) -> str | None:
    """Check that the two tensors have the same meaning and return the shared logit mode, if any."""
    if student.info.layout != teacher.info.layout or student.spatial_size != teacher.spatial_size:
        raise ConfigError(
            f"{path}: incompatible layouts or spatial sizes "
            f"{student.info.layout}{student.spatial_size} and {teacher.info.layout}{teacher.spatial_size}."
        )
    if student.outputs_cosines != teacher.outputs_cosines:
        raise ConfigError(f"{path}: cannot compare cosine scores to raw logits.")
    left, right = student.task, teacher.task
    if student.is_representation and teacher.is_representation:
        return None
    if left is None or right is None or not (isinstance(left, type(right)) or isinstance(right, type(left))):
        raise ConfigError(f"{path}: incompatible task outputs {type(left).__name__} and {type(right).__name__}.")
    a, b = left.target_info, right.target_info
    if a.geometry != b.geometry or a.num_outputs != b.num_outputs or a.value_range != b.value_range:
        raise ConfigError(f"{path}: tasks must have matching geometry, num_outputs and value_range.")
    if isinstance(left, BinnedRegressionTask) and isinstance(right, BinnedRegressionTask):
        if not torch.equal(left.bin_centers, right.bin_centers):
            raise ConfigError(f"{path}: tasks must have matching bin_centers.")
        return None
    if isinstance(left, RegressionTask):
        return None
    mode = left.logit_mode
    if mode not in _LOGIT_MODES or mode != right.logit_mode:
        raise ConfigError(
            f"{path}: unsupported or incompatible task output modes for {left.name!r} and {right.name!r}."
        )
    if a.classes is None or a.classes != b.classes:
        raise ConfigError(f"{path}: expected the same ordered classes, got {a.classes} and {b.classes}.")
    return str(mode)


def _build_term(
    path: str, config: DistillationTermConfig, student: _Source, teacher: _Source, catalog: ComponentCatalog
) -> DistillationTerm:
    mode = _validate_pair(path, student, teacher)
    representation = student.is_representation
    if config.projection is not None and not representation:
        raise ConfigError(f"{path}.projection is only supported for features and embeddings.")
    if config.projection is None and student.info.channels != teacher.info.channels:
        hint = " Add a projection." if representation else ""
        raise ConfigError(f"{path}: channels differ ({student.info.channels} and {teacher.info.channels}).{hint}")

    registry = catalog.lookup(Category.LOSSES)
    loss = instantiate_module(config.loss, registry, path=f"{path}.loss", context={"mode": mode})
    if isinstance(loss, CosineDistanceLoss):
        if not representation:
            raise ConfigError(f"{path}.loss: cosine_distance requires features or embeddings.")
    elif isinstance(loss, LogitKLLoss):
        if mode is None or student.outputs_cosines or loss.mode != mode:
            raise ConfigError(f"{path}.loss: logit_kl requires matching task modes and non-cosine logits.")
    else:
        validate_distillation_loss(loss, path=f"{path}.loss")

    projection = None
    if config.projection is not None:
        projection = instantiate_module(
            config.projection,
            catalog.lookup(Category.PROJECTIONS),
            path=f"{path}.projection",
            in_features=student.info.channels,
            out_features=teacher.info.channels,
        )
        if not isinstance(projection, Head):
            raise ConfigError(f"{path}.projection must build an mlfw.models.Head.")
        try:
            projection.validate_layout(student.info, teacher.info)
        except ConfigError as exc:
            raise ConfigError(f"{path}.projection: {exc}") from exc
    return DistillationTerm(
        student=student.select, teacher=teacher.select, loss=loss, projection=projection, weight=config.weight
    )
