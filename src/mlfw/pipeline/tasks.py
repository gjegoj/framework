"""Task, loss, metric, and head-loss compatibility assembly."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    MetricConfig,
    TaskConfig,
    instantiate,
    read_parameters,
    resolve_callable,
    split_forwarded_losses,
)
from mlfw.core import (
    Category,
    ComponentCatalog,
    ConfigError,
    FrameworkError,
    Registry,
    RegistryError,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.data import LabelEncoder, PreparedData
from mlfw.losses import iter_loss_terms
from mlfw.metrics.results import is_native_plot, matches_metric_key, validate_curve_options
from mlfw.models import FeatureKey, Model
from mlfw.pipeline.data import InputGrouping, validate_in_batch_negatives
from mlfw.pipeline.export import resolve_task_export
from mlfw.tasks import Task


@dataclass(frozen=True, slots=True)
class BuiltTasks:
    """All constructed tasks (including schema-only carry-over heads), supervised subset, and metrics."""

    tasks: dict[str, Task]
    tasks_with_loss: dict[str, Task]
    metrics: dict[str, dict[str | None, dict[str, Any]]]

    @property
    def outputs(self) -> dict[str, TensorInfo]:
        """Required model head output layout per task."""
        return {name: task.output_info for name, task in self.tasks.items()}


def build_tasks(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    prepared: PreparedData,
    grouping: InputGrouping,
    active_stages: Collection[Stage] = tuple(Stage),
) -> BuiltTasks:
    """Construct all configured tasks together with their losses, output info, and metrics."""
    tasks: dict[str, Task] = {}
    tasks_with_loss: dict[str, Task] = {}
    metrics: dict[str, dict[str | None, dict[str, Any]]] = {}
    has_projection = config.model.projection is not None

    for task_name, task_config in config.tasks.items():
        task = build_task_shell(
            task_name, task_config, catalog, target_info=prepared.info.targets.get(task_name), grouping=grouping
        )
        tasks[task_name] = task
        if not task.target_info.has_target and task_config.target_encoder is not None:
            _validate_schema_only_task(task_name, task_config)
            continue
        if grouping.is_grouped:
            _validate_grouped_task(task_name, task_config, has_projection=has_projection)

        loss = None
        if task_config.loss is not None:
            loss = _build_task_loss(
                task_config.loss,
                catalog,
                prepared=prepared,
                task_name=task_name,
                loss_kwargs=task.loss_kwargs(),
            )
        task.set_loss(loss)
        task.lr = task_config.lr
        if getattr(task.loss, "uses_in_batch_negatives", False):
            validate_in_batch_negatives(config, prepared, stages=active_stages)
        tasks_with_loss[task_name] = task
        if task_config.metrics:
            metrics[task_name] = _build_task_metrics(
                task_config.metrics, catalog, task=task, has_tracking=bool(config.tracking)
            )

    return BuiltTasks(tasks=tasks, tasks_with_loss=tasks_with_loss, metrics=metrics)


def build_task_shell(
    task_name: str,
    task_config: TaskConfig,
    catalog: ComponentCatalog,
    *,
    target_info: TargetInfo | None,
    grouping: InputGrouping,
) -> Task:
    """Construct a task without losses or metrics, verifying export mode and input grouping."""
    task = _instantiate_task(task_config, catalog, target_info or TargetInfo(task_name, has_target=False))
    if task_config.export is not None:
        # Factory targets are only known after construction; validate_exports covers classes earlier.
        resolve_task_export(task, task_config.export)
    task.resolve_inputs(group_size=grouping.group_size, named=grouping.named)
    return task


def validate_head_loss_pairs(model: Model, tasks: Mapping[str, Task]) -> None:
    """Verify that cosine-requiring losses are paired with heads outputting cosines."""
    for task_name, task in tasks.items():
        head = model.heads[task_name]
        if getattr(head, "outputs_cosines", False):
            continue
        for path, term in iter_loss_terms(task.require_loss(), f"tasks.{task_name}.loss"):
            if getattr(term, "requires_cosines", False):
                raise ConfigError(
                    f"{path}: {type(term).__name__} requires a head that outputs cosines "
                    f"(e.g. 'head: {{_target_: cosine}}'), got {type(head).__name__}.",
                )


def validate_monitor(config: ExperimentConfig, monitor: object, *, path: str) -> None:
    """Reject monitors referencing unavailable aggregate losses or disabled training metrics."""
    if monitor == "val/loss" and not any(task.weight > 0 for task in config.tasks.values()):
        raise ConfigError(f"{path} monitors 'val/loss' but all task weights are zero. Choose a task metric instead.")
    if not config.training.train_metrics and isinstance(monitor, str):
        key = monitor.strip()
        if any(
            matches_metric_key(key, f"train/{task_name}/{metric_name}")
            for task_name, task_config in config.tasks.items()
            for metric_name in task_config.metrics
        ):
            raise ConfigError(
                f"{path} monitors '{monitor}' but training.train_metrics is false. "
                "Enable training.train_metrics or monitor a validation metric or loss."
            )


def _instantiate_task(task_config: TaskConfig, catalog: ComponentCatalog, target_info: TargetInfo) -> Task:
    """Check that the task preserves its configured name, supervision and weight."""
    task_name = target_info.name
    task = instantiate(
        task_config, catalog.lookup(Category.TASKS), target_info=target_info, context={"weight": task_config.weight}
    )
    if not isinstance(task, Task):
        raise ConfigError(f"Task '{task_name}' must build an mlfw.tasks.Task.")
    if task.name != task_name:
        raise ConfigError(f"Task '{task_name}' was constructed with a different name '{task.name}'.")
    if task.target_info != target_info:
        raise ConfigError(f"Task '{task_name}' must preserve the metadata supplied by target_encoder.")
    if task.weight != task_config.weight:
        raise ConfigError(f"Task '{task_name}' expected weight {task_config.weight}, got {task.weight}.")
    return task


def _validate_schema_only_task(task_name: str, task_config: TaskConfig) -> None:
    issues: list[str] = []
    if task_config.weight != 0.0:
        issues.append("set weight=0.0")
    forbidden = [
        label
        for label, present in (
            ("loss", task_config.loss is not None),
            ("metrics", bool(task_config.metrics)),
            ("lr", task_config.lr is not None),
        )
        if present
    ]
    if forbidden:
        issues.append(f"remove {', '.join(forbidden)}")
    if issues:
        raise ConfigError(
            f"tasks.{task_name} has target_encoder with column=None; {'; '.join(issues)}.",
        )


def _validate_grouped_task(task_name: str, task_config: TaskConfig, *, has_projection: bool) -> None:
    if task_config.metrics:
        raise ConfigError(f"Task '{task_name}' does not support metrics. Monitor loss instead.")
    head = task_config.head
    if has_projection and head and head.source not in (None, FeatureKey.EMBEDDING):
        raise ConfigError(f"Task '{task_name}' must read 'embedding' when using model.projection.")
    if task_config.loss is None:
        raise ConfigError(f"Task '{task_name}' requires an explicit loss.")


def _accepts_class_priors(term_config: ComponentConfig, registry: Registry[Any]) -> bool:
    try:
        factory = resolve_callable(term_config, registry)
    except ConfigError, RegistryError:
        return False
    parameters = read_parameters(factory)
    return parameters is not None and "class_priors" in parameters


def _compute_train_class_priors(prepared: PreparedData, *, task_name: str, path: str) -> list[float]:
    dataset = prepared.datasets.get(Stage.TRAIN)
    if dataset is None:
        raise ConfigError(
            f"{path}: automatic class_priors requires a '{Stage.TRAIN}' split; provide class_priors explicitly in YAML."
        )
    encoder = dataset.targets.get(task_name)
    if not isinstance(encoder, LabelEncoder) or encoder.column is None:
        raise ConfigError(
            f"{path}: automatic class_priors requires LabelEncoder; provide class_priors explicitly in YAML."
        )
    counts = encoder.count_classes(dataset.columns[encoder.column])
    missing = [name for name, count in zip(encoder.classes, counts, strict=True) if count == 0]
    if missing:
        raise ConfigError(
            f"{path}: cannot compute class_priors because training split has 0 samples for class(es) {missing}; "
            "adjust split or provide class_priors explicitly."
        )
    return [float(count) for count in counts]


def _build_task_loss(
    loss_config: ComponentConfig,
    catalog: ComponentCatalog,
    *,
    prepared: PreparedData,
    task_name: str,
    loss_kwargs: Mapping[str, Any],
) -> nn.Module:
    path = f"tasks.{task_name}.loss"
    registry = catalog.lookup(Category.LOSSES)
    cached_priors: list[float] | None = None

    def _term_context(term_config: ComponentConfig, term_path: str) -> dict[str, Any]:
        nonlocal cached_priors
        term_kwargs: Mapping[str, Any] = loss_kwargs
        if "class_priors" not in term_config.extra_kwargs() and _accepts_class_priors(term_config, registry):
            if cached_priors is None:
                cached_priors = _compute_train_class_priors(prepared, task_name=task_name, path=term_path)
            term_kwargs = {**loss_kwargs, "class_priors": cached_priors}
        return _resolve_task_context(term_config, term_kwargs, term_path)

    def _build_loss_term(term_config: ComponentConfig, term_path: str) -> nn.Module:
        split = split_forwarded_losses(term_config, registry, path=term_path)
        if split is not None:
            outer, children = split
            built_children = {
                child_name: _build_loss_term(child_cfg, f"{term_path}.losses.{child_name}")
                for child_name, child_cfg in children.items()
            }
            context = _term_context(outer, term_path)
            return instantiate_module(outer, registry, path=term_path, context=context, losses=built_children)
        context = _term_context(term_config, term_path)
        return instantiate_module(term_config, registry, path=term_path, context=context)

    return _build_loss_term(loss_config, path)


def _build_task_metrics(
    metric_configs: Mapping[str, MetricConfig],
    catalog: ComponentCatalog,
    *,
    task: Task,
    has_tracking: bool,
) -> dict[str | None, dict[str, Any]]:
    metric_registry = catalog.lookup(Category.METRICS)
    kwargs_by_view: dict[str | None, dict[str, Any]] = {}
    metrics_by_view: dict[str | None, dict[str, Any]] = {}
    for metric_name, metric_config in metric_configs.items():
        view = metric_config.view
        if view not in kwargs_by_view:
            kwargs_by_view[view] = task.metric_kwargs(view=view)
        path = f"tasks.{task.name}.metrics.{metric_name}"
        context = _resolve_task_context(metric_config, kwargs_by_view[view], path)
        # A metric may omit dimension hints, but must handle every ignored target it receives.
        ignore_index = context.pop("ignore_index", None)
        required = {} if ignore_index is None else {"ignore_index": ignore_index}
        metric = instantiate_module(metric_config, metric_registry, path=path, context=context, **required)
        if not has_tracking and is_native_plot(metric):
            raise ConfigError(f"{path} requires tracking. Configure a tracker or choose a scalar metric.")
        validate_curve_options(metric, path=path)
        metrics_by_view.setdefault(view, {})[metric_name] = metric
    return metrics_by_view


def _resolve_task_context(component_config: ComponentConfig, context: Mapping[str, Any], path: str) -> dict[str, Any]:
    """Allow explicit loss and metric arguments when they match the task's values."""
    params = component_config.extra_kwargs()
    for key, value in params.items():
        if key in context and value != context[key]:
            raise ConfigError(f"{path}.{key}={value!r} disagrees with task context ({context[key]!r}).")
    return {key: value for key, value in context.items() if key not in params}


def instantiate_module(
    component_config: ComponentConfig,
    registry: Registry[Any],
    *,
    path: str,
    context: Mapping[str, Any] | None = None,
    **required: Any,
) -> nn.Module:
    """Build a module and report constructor errors at its declaration."""
    # ConfigError and DataError both inherit from (FrameworkError, ValueError); re-raise other framework errors intact.
    try:
        built = instantiate(component_config, registry, context=context, **required)
    except ConfigError as exc:
        raise ConfigError(f"{path} ({component_config.target}): {exc}") from exc
    except FrameworkError:
        raise
    except ValueError as exc:
        raise ConfigError(f"{path} ({component_config.target}): {exc}") from exc
    if not isinstance(built, nn.Module):
        raise ConfigError(f"{path} must build a torch.nn.Module.")
    return built
