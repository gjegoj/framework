"""Metric collections and update history for one training, validation or test pass."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import torch
from torchmetrics import Metric, MetricCollection

from mlfw.core import Batch, ConfigError, ModelOutput, Stage
from mlfw.metrics.results import MetricResults
from mlfw.tasks import Task

type TaskMetricGroups = Mapping[str | None, MetricCollection | Mapping[str, Metric]]


def _metric_declarations(task: Task, declared: TaskMetricGroups) -> dict[str | None, dict[str, Metric]]:
    """Keep the caller's public metric names, independent of collection grouping and reductions."""
    groups: dict[str | None, dict[str, Metric]] = {}
    seen_names: set[str] = set()
    for view, group in declared.items():
        task.validate_metric_view(view)
        if not group:
            continue
        members = dict(group.items(copy_state=False)) if isinstance(group, MetricCollection) else dict(group)
        for name, metric in members.items():
            path = f"tasks.{task.name}.metrics.{name}"
            if name == "loss":
                raise ConfigError(f"{path}: 'loss' is reserved for the task loss.")
            if name in seen_names:
                raise ConfigError(f"Duplicate metric name '{name}' across views for task '{task.name}'.")
            if not isinstance(metric, Metric):
                raise ConfigError(f"{path} must be a torchmetrics.Metric, got {type(metric).__name__}.")
            seen_names.add(name)
        groups[view] = members
    return groups


def _fresh_collection(task_name: str, members: Mapping[str, Metric]) -> MetricCollection:
    """Clone each member separately. Cloning a populated collection preserves shared state lists."""
    metrics: dict[str, Metric | MetricCollection] = {name: metric.clone() for name, metric in members.items()}
    # Equal counts on the first batch do not imply equal thresholds or update rules.
    try:
        collection = MetricCollection(metrics, compute_groups=False)
    except KeyError as exc:
        raise ConfigError(f"tasks.{task_name}.metrics: invalid metric name: {exc}") from exc
    collection.reset()
    return collection


def build_stage_metrics(
    tasks: Mapping[str, Task], declared: Mapping[str, TaskMetricGroups]
) -> dict[Stage, StageMetrics]:
    """Validate declarations once and give each stage independent collections."""
    unknown_tasks = sorted(set(declared) - set(tasks))
    if unknown_tasks:
        raise ConfigError(f"Metrics declared for unknown task(s) {unknown_tasks}; tasks: {sorted(tasks)}.")
    groups = {name: _metric_declarations(tasks[name], metrics) for name, metrics in declared.items()}
    return {stage: StageMetrics(stage, groups) for stage in Stage}


class StageMetrics:
    """Only updated views contribute to the current pass, including metrics that delegate their updates."""

    def __init__(
        self,
        stage: Stage,
        groups: Mapping[str, dict[str | None, dict[str, Metric]]],
    ) -> None:
        self.stage = stage
        self.collections = {
            name: {view: _fresh_collection(name, members) for view, members in views.items()}
            for name, views in groups.items()
        }
        self._task_log_keys: set[str] = set()
        self._class_keys: set[str] = set()
        self._updated_views: dict[tuple[str, str | None], tuple[str, ...] | None] = {}

    def __getitem__(self, task: str) -> dict[str | None, MetricCollection]:
        return self.collections[task]

    def iter_collections(self) -> Iterator[MetricCollection]:
        """Yield each MetricCollection in deterministic registration order."""
        for views in self.collections.values():
            yield from views.values()

    def record_log_key(self, key: str) -> None:
        """Reserve a task-logged key so epoch metrics cannot collide with it."""
        self._task_log_keys.add(key)

    def metric_directions(self) -> dict[str, bool | None]:
        """Return ``task/alias -> higher_is_better`` for every declared metric."""
        directions: dict[str, bool | None] = {}
        for task_name, views in self.collections.items():
            for collection in views.values():
                for alias, metric in collection.items(copy_state=False):
                    higher = getattr(metric, "higher_is_better", None)
                    directions[f"{task_name}/{alias}"] = higher if isinstance(higher, bool) else None
        return directions

    def class_metric_keys(self) -> set[str]:
        """Return logged keys produced by per-class metric expansions."""
        return set(self._class_keys)

    @torch.no_grad()
    def update(self, name: str, task: Task, output: ModelOutput, batch: Batch) -> None:
        for view, collection in self.collections.get(name, {}).items():
            pair = task.metric_inputs(output, batch, self.stage, view=view)
            if pair is not None:
                collection.update(*pair)
                self._updated_views[name, view] = task.target_info.classes if view is None else None

    def compute(self) -> MetricResults:
        results = MetricResults(self._task_log_keys)
        for name, views in self.collections.items():
            for view, collection in views.items():
                if (name, view) not in self._updated_views:
                    continue
                classes = self._updated_views[name, view]
                for alias, metric in collection.items(copy_state=False):
                    path = f"{self.stage}/{name}/{alias}"
                    results.collect(path, metric, classes=classes)
        self._class_keys.update(results.class_series)
        return results

    def reset(self) -> None:
        for name, view in self._updated_views:
            self.collections[name][view].reset()
        self._updated_views.clear()
        self._task_log_keys.clear()
