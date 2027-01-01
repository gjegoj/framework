"""Callback validation, cross-component wiring, and ordering."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from typing import Any, cast

from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    EMAWeightAveraging,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
    ProgressBar,
    WeightAveraging,
)
from torch import nn

from mlfw.callbacks import (
    SUPPORTED_PREVIEW_KINDS,
    Anneal,
    DatasetSummary,
    Freeze,
    ImageNormalization,
    PreviewKind,
    SampleGrid,
    TaskPreview,
)
from mlfw.callbacks._schedule import resolve_epoch_threshold
from mlfw.config import ExperimentConfig, instantiate, resolve_callable
from mlfw.core import (
    Category,
    CheckpointWeights,
    ComponentCatalog,
    ConfigError,
    ExperimentTracker,
    HtmlTracker,
    Modality,
    Stage,
)
from mlfw.data import SOURCE_COLUMN, PreparedData, collect_dataset_statistics
from mlfw.losses import CompositeLoss
from mlfw.models import Adapter, ImageModel, Model
from mlfw.pipeline.tasks import validate_monitor
from mlfw.tasks import Task
from mlfw.transforms import extract_normalization

log = logging.getLogger(__name__)

_SINGLETON_CALLBACKS: tuple[tuple[type[Callback], str], ...] = (
    (WeightAveraging, "weight averaging"),
    (ModelSummary, "model summary"),
    (ProgressBar, "progress bar"),
    (DatasetSummary, "dataset summary"),
)
_MISSING = object()


def validate_callbacks(config: ExperimentConfig, catalog: ComponentCatalog) -> None:
    """Validate statically resolvable callback classes against tracking and Trainer flags."""
    callback_registry = catalog.lookup(Category.CALLBACKS)
    for name, callback_config in config.callbacks.items():
        callback_target = resolve_callable(callback_config, callback_registry)
        if not isinstance(callback_target, type):
            continue
        _validate_callback_environment(
            name,
            callback_config.target,
            callback_target,
            config=config,
            monitor=callback_config.extra_kwargs().get("monitor"),
        )


def build_callbacks(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    model: Model,
    tasks: Mapping[str, Task],
    has_test: bool,
    tasks_without_loss: Sequence[str] = (),
    carryover_tasks: Sequence[str] | None = None,
    adapter: Adapter | None = None,
    trackers: Mapping[str, ExperimentTracker] | None = None,
    prepared: PreparedData | None = None,
) -> list[Callback]:
    """Instantiate, validate, wire, and order configured Lightning callbacks."""
    registry = catalog.lookup(Category.CALLBACKS)
    callbacks: list[Callback] = []
    seen_singletons: dict[type[Callback], tuple[str, Callback]] = {}
    frozen_parameters: dict[int, str] = {}
    annealed_targets: dict[tuple[str, str], str] = {}
    checkpoints: list[str] = []
    weights_only_checkpoints: list[str] = []
    effective_carryover = tasks_without_loss if carryover_tasks is None else carryover_tasks
    carryover_heads = tuple(f"heads.{name}" for name in effective_carryover)
    adapted_param_ids: frozenset[int] = (
        frozenset(id(param) for param in adapter.trainable_parameters()) if adapter is not None else frozenset()
    )

    for name, callback_config in config.callbacks.items():
        callback = instantiate(callback_config, registry)
        if not isinstance(callback, Callback):
            raise ConfigError(
                f"callbacks.{name} ({callback_config.target}) must build a lightning Callback, "
                f"got {type(callback).__name__}.",
            )
        _register_singleton_callback(name, callback, seen_singletons)
        _validate_callback_environment(
            name,
            callback_config.target,
            type(callback),
            config=config,
            monitor=getattr(callback, "monitor", None),
        )
        if isinstance(callback, ModelCheckpoint):
            checkpoints.append(name)
            if callback.save_weights_only:
                weights_only_checkpoints.append(name)
        if isinstance(callback, Freeze):
            _validate_freeze_overlap(
                name,
                callback,
                model,
                frozen_parameters,
                max_epochs=config.training.max_epochs,
                adapted_param_ids=adapted_param_ids,
            )
        if isinstance(callback, Anneal):
            _validate_anneal_callback(
                name,
                callback,
                tasks,
                config.training.max_epochs,
                annealed_targets,
                tasks_without_loss=tasks_without_loss,
            )
        if isinstance(callback, DatasetSummary) and prepared is not None:
            has_html = any(isinstance(tracker, HtmlTracker) for tracker in (trackers or {}).values())
            callback.attach(
                report_name=f"{config.run.project} · {config.run.name}",
                collect_stats=partial(collect_dataset_statistics, prepared, include_masks=callback.include_masks),
                has_html_tracker=has_html,
            )
        if isinstance(callback, SampleGrid):
            _attach_sample_grid(
                name,
                callback,
                model=model,
                tasks=tasks,
                tasks_without_loss=tasks_without_loss,
                trackers=trackers or {},
                prepared=prepared,
                seed=config.run.seed,
            )
        callbacks.append(callback)

    _validate_averaging_checkpoints(
        seen_singletons.get(WeightAveraging),
        checkpoints,
        weights_only_checkpoints,
        has_test=has_test,
    )
    if carryover_heads:
        if adapted_param_ids:
            for head_path in carryover_heads:
                head_module = model.get_submodule(head_path)
                if any(id(param) in adapted_param_ids for param in head_module.parameters()):
                    raise ConfigError(
                        f"model.adapter cannot adapt carry-over head '{head_path}' because carry-over heads are "
                        "permanently frozen."
                    )
        callbacks.extend(_build_carryover_freezes(config, callbacks, model, carryover_heads))

    # Run ModelSummary after other on_fit_start hooks (e.g. Freeze) so trainable parameter counts stay accurate.
    return [callback for callback in callbacks if not isinstance(callback, ModelSummary)] + [
        callback for callback in callbacks if isinstance(callback, ModelSummary)
    ]


def _validate_callback_environment(
    name: str,
    target_label: str,
    callback_type: type[Any],
    *,
    config: ExperimentConfig,
    monitor: object,
) -> None:
    if issubclass(callback_type, (ModelCheckpoint, EarlyStopping)):
        validate_monitor(config, monitor, path=f"callbacks.{name}")
    if not config.tracking and issubclass(callback_type, (LearningRateMonitor, SampleGrid)):
        raise ConfigError(f"callbacks.{name} ({target_label}) requires tracking. Configure a tracker or remove it.")
    if config.training.extra_kwargs().get("enable_progress_bar") is False and issubclass(callback_type, ProgressBar):
        raise ConfigError(
            f"callbacks.{name} conflicts with training.enable_progress_bar=False. "
            "Remove the callback or enable the progress bar.",
        )


def _register_singleton_callback(
    name: str,
    callback: Callback,
    seen_singletons: dict[type[Callback], tuple[str, Callback]],
) -> None:
    for base, label in _SINGLETON_CALLBACKS:
        if not isinstance(callback, base):
            continue
        if base in seen_singletons:
            other = seen_singletons[base][0]
            raise ConfigError(
                f"callbacks.{name} conflicts with callbacks.{other}: only one {label} callback can be configured.",
            )
        seen_singletons[base] = (name, callback)


def _iter_freeze_parameters(targets: Sequence[nn.Module | nn.Parameter]) -> Iterator[nn.Parameter]:
    for target in targets:
        if isinstance(target, nn.Parameter):
            yield target
        else:
            yield from target.parameters()


def _build_carryover_freezes(
    config: ExperimentConfig,
    callbacks: Sequence[Callback],
    model: Model,
    carryover_heads: Sequence[str],
) -> list[Freeze]:
    user_freezes = [
        (name, callback)
        for name, callback in zip(config.callbacks, callbacks, strict=True)
        if isinstance(callback, Freeze)
    ]
    covered_permanent: set[str] = set()
    for head_path in carryover_heads:
        head_module = model.get_submodule(head_path)
        head_param_ids = {id(param) for param in head_module.parameters()}
        for freeze_name, freeze_callback in user_freezes:
            targets = freeze_callback.resolve_targets(model)
            target_modules = {mod for target in targets if isinstance(target, nn.Module) for mod in target.modules()}
            target_param_ids = {id(param) for param in _iter_freeze_parameters(targets)}
            overlaps = head_module in target_modules or bool(head_param_ids & target_param_ids)
            if not overlaps:
                continue
            if freeze_callback.until is not None or freeze_callback.train_bn:
                raise ConfigError(
                    f"callbacks.{freeze_name} cannot temporarily freeze or train BatchNorm on carry-over head "
                    f"'{head_path}'. Use a permanent Freeze with train_bn=False or omit it.",
                )
            if head_module in target_modules or (head_param_ids and head_param_ids <= target_param_ids):
                covered_permanent.add(head_path)
    uncovered = [head_path for head_path in carryover_heads if head_path not in covered_permanent]
    return [Freeze(modules=uncovered, until=None, train_bn=False)] if uncovered else []


def _validate_freeze_overlap(
    name: str,
    callback: Freeze,
    model: Model,
    frozen_parameters: dict[int, str],
    *,
    max_epochs: int,
    adapted_param_ids: frozenset[int] = frozenset(),
) -> None:
    until_epoch = resolve_epoch_threshold(callback.until, max_epochs, field=f"callbacks.{name}.until")
    effectively_permanent = until_epoch is None or until_epoch >= max_epochs
    for parameter in _iter_freeze_parameters(callback.resolve_targets(model)):
        parameter_id = id(parameter)
        if effectively_permanent and parameter_id in adapted_param_ids:
            raise ConfigError(
                f"callbacks.{name} permanently freezes parameters adapted by model.adapter "
                f"(until={callback.until!r}, max_epochs={max_epochs}); "
                "remove Freeze or set 'until' below training.max_epochs."
            )
        if (other := frozen_parameters.get(parameter_id)) is not None and other != name:
            raise ConfigError(f"callbacks.{name} overlaps with callbacks.{other} on shared model parameters.")
        frozen_parameters[parameter_id] = name


def _validate_anneal_callback(
    name: str,
    callback: Anneal,
    tasks: Mapping[str, Task],
    max_epochs: int,
    annealed_targets: dict[tuple[str, str], str],
    *,
    tasks_without_loss: Sequence[str],
) -> None:
    key = (callback.task, callback.parameter)
    if (other := annealed_targets.get(key)) is not None:
        raise ConfigError(
            f"callbacks.{name} conflicts with callbacks.{other}: both anneal '{callback.task}.{callback.parameter}'.",
        )
    annealed_targets[key] = name
    callback.attach_target(*_resolve_anneal_target(callback, tasks, tasks_without_loss=tasks_without_loss))
    callback.resolve_epoch_range(max_epochs)


def _resolve_anneal_target(
    callback: Anneal,
    tasks: Mapping[str, Task],
    *,
    tasks_without_loss: Sequence[str] = (),
) -> tuple[Callable[[], float], Callable[[float], None]]:
    task = tasks.get(callback.task)
    if task is None:
        raise ConfigError(f"Anneal: unknown task '{callback.task}'. Available tasks: {sorted(tasks)}.")
    if callback.task in tasks_without_loss or task.loss is None:
        raise ConfigError(f"Anneal: task '{callback.task}' has no loss and cannot be annealed.")

    term, separator, attribute = callback.parameter.partition(".")
    if not separator:
        term, attribute = "", callback.parameter

    if not term and attribute == "weight":
        _require_nonnegative_anneal_range(callback)
        return (lambda: task.weight, task.set_weight)

    loss = task.require_loss()
    if isinstance(loss, CompositeLoss) and term == "weights":
        if attribute not in loss.losses:
            raise ConfigError(
                f"Anneal: unknown loss term '{attribute}' on task '{callback.task}'. "
                f"Available terms: {list(loss.losses)}."
            )
        _require_nonnegative_anneal_range(callback)
        return (lambda: loss.weights[attribute], lambda value: loss.set_weight(attribute, value))

    target = _resolve_anneal_loss_module(loss, task_name=callback.task, term=term, parameter=callback.parameter)
    current = getattr(target, attribute, _MISSING)
    if current is _MISSING:
        raise ConfigError(
            f"Anneal: {type(target).__name__} on task '{callback.task}' has no public float parameter '{attribute}'.",
        )
    if type(current) is not float:
        raise ConfigError(
            f"Anneal: '{callback.task}.{callback.parameter}' on {type(target).__name__} must be a float attribute, "
            f"got {type(current).__name__} ({current!r}).",
        )
    return (lambda: float(getattr(target, attribute)), lambda value: setattr(target, attribute, value))


def _resolve_anneal_loss_module(
    loss: nn.Module,
    *,
    task_name: str,
    term: str,
    parameter: str,
) -> nn.Module:
    if isinstance(loss, CompositeLoss):
        if not term:
            raise ConfigError(
                f"Anneal: task '{task_name}' uses a composite loss with terms {list(loss.losses)}; "
                f"specify '<term>.{parameter}' or 'weights.<term>'.",
            )
        if term not in loss.losses:
            raise ConfigError(
                f"Anneal: unknown loss term '{term}' on task '{task_name}'. Available terms: {list(loss.losses)}.",
            )
        return loss.losses[term]
    if term:
        raise ConfigError(
            f"Anneal: task '{task_name}' uses {type(loss).__name__} (not a composite loss), "
            f"so term '{term}' in '{parameter}' is invalid.",
        )
    return loss


def _require_nonnegative_anneal_range(callback: Anneal) -> None:
    if callback.start < 0.0 or callback.end < 0.0:
        raise ConfigError(
            f"Anneal: '{callback.task}.{callback.parameter}' requires nonnegative start/end, "
            f"got start={callback.start}, end={callback.end}.",
        )


def _validate_averaging_checkpoints(
    averaging: tuple[str, Callback] | None,
    checkpoints: list[str],
    weights_only_checkpoints: list[str],
    *,
    has_test: bool,
) -> None:
    if averaging is None:
        return
    averaging_name, averaging_callback = averaging
    is_native_averaging = type(averaging_callback) in {WeightAveraging, EMAWeightAveraging}
    if not isinstance(averaging_callback, CheckpointWeights) and weights_only_checkpoints:
        hint = (
            "Use '_target_: ema' instead."
            if is_native_averaging
            else "Implement CheckpointWeights or set save_weights_only=False."
        )
        raise ConfigError(
            f"callbacks.{weights_only_checkpoints[0]} with save_weights_only=True skips callbacks.{averaging_name} "
            f"(WeightAveraging.on_save_checkpoint) and would save raw non-averaged weights. {hint}",
        )
    if is_native_averaging and has_test and checkpoints:
        raise ConfigError(
            f"callbacks.{averaging_name} ({type(averaging_callback).__name__}) overwrites loaded checkpoint weights "
            "with raw training weights during trainer.test(ckpt_path='best'). "
            "Use '_target_: ema' for EMA averaging.",
        )


def _attach_sample_grid(
    name: str,
    callback: SampleGrid,
    *,
    model: Model,
    tasks: Mapping[str, Task],
    tasks_without_loss: Sequence[str],
    trackers: Mapping[str, ExperimentTracker],
    prepared: PreparedData | None,
    seed: int = 0,
) -> None:
    if not any(isinstance(tracker, HtmlTracker) for tracker in trackers.values()):
        raise ConfigError(
            f"callbacks.{name} (SampleGrid) requires at least one tracker supporting HTML rendering "
            "(for example, clearml).",
        )
    image_input: str | None = None
    source_resolvers: dict[Stage, Callable[[int], str | None]] = {}
    normalizations: dict[Stage, ImageNormalization] = {}
    if prepared is not None:
        image_keys = [key for key, info in prepared.info.inputs.items() if info.modality == Modality.IMAGE]
        if isinstance(model, ImageModel):
            image_input = model.inputs[0] if model.inputs else None
        elif len(image_keys) == 1:
            image_input = image_keys[0]
        elif len(image_keys) > 1:
            log.warning(
                "callbacks.%s (SampleGrid) skipped image selection because model %s has ambiguous image inputs %s.",
                name,
                type(model).__name__,
                image_keys,
            )
        if image_input is not None:
            for stage_name, dataset in prepared.datasets.items():
                stage = Stage(stage_name)
                source_resolvers[stage] = partial(dataset.resolve_source, image_input)
                stats = extract_normalization(dataset.transforms).get(image_input)
                if stats is not None:
                    normalizations[stage] = ImageNormalization(
                        mean=tuple(stats["mean"]),
                        std=tuple(stats["std"]),
                    )

    previews: list[TaskPreview] = []
    skipped: list[str] = []
    no_loss_set = set(tasks_without_loss)
    for task_name, task in tasks.items():
        raw_kind = task.preview_kind
        if raw_kind is None:
            skipped.append(task_name)
            continue
        if raw_kind not in SUPPORTED_PREVIEW_KINDS:
            valid = sorted(SUPPORTED_PREVIEW_KINDS)
            raise ConfigError(
                f"tasks.{task_name} ({type(task).__name__}) declares unknown preview_kind {raw_kind!r}; "
                f"expected one of {valid} or None."
            )
        kind = cast(PreviewKind, raw_kind)
        classes = task.target_info.classes or ()
        if kind in {"binary_classification", "binary_segmentation"} and len(classes) != 2:
            classes = ("0", "1")
        previews.append(
            TaskPreview(
                name=task_name,
                kind=kind,
                predict=task.predict,
                classes=classes,
                ignore_index=task.target_info.ignore_index,
                has_target=task.target_info.has_target and task_name not in no_loss_set,
            )
        )
    callback.attach(
        image_input=image_input,
        source_resolvers=source_resolvers,
        source_meta_key=_multi_source_meta_key(prepared),
        normalizations=normalizations,
        tasks=previews,
        skipped_tasks=skipped,
        seed=seed,
        state_name=name,
    )


def _multi_source_meta_key(prepared: PreparedData | None) -> str | None:
    if prepared is None:
        return None
    distinct = {src for dataset in prepared.datasets.values() for src in dataset.source_names}
    return SOURCE_COLUMN if len(distinct) > 1 else None
