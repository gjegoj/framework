"""Metric collections and update history for one training, validation or test pass."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.wrappers import ClasswiseWrapper

from mlfw.core import Batch, ConfigError, DataError, ModelOutput, Stage
from mlfw.data.sources import SOURCE_COLUMN
from mlfw.metrics.results import MetricResults, is_native_plot
from mlfw.tasks import Task

type TaskMetricGroups = Mapping[str | None, MetricCollection | Mapping[str, Metric]]
type SourceGroups = tuple[list[str], dict[str, list[int]]]


def _escape_source_key(source: str) -> str:
    return source.replace("%", "%25").replace("/", "%2F")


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
    tasks: Mapping[str, Task],
    declared: Mapping[str, TaskMetricGroups],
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
        self.sources: tuple[str, ...] = ()
        self._known_sources: frozenset[str] = frozenset()
        self._source_collections: dict[tuple[str, str | None], dict[str, MetricCollection]] = {}
        self._task_log_keys: set[str] = set()
        self._class_keys: set[str] = set()
        self._source_entries: dict[str, tuple[str, str]] = {}
        self._updated_views: dict[tuple[str, str | None], tuple[str, ...] | None] = {}
        self._updated_source_views: set[tuple[str, str, str | None]] = set()

    def set_sources(self, sources: Sequence[str]) -> None:
        """Clone eligible metrics from the active collections for per-source evaluation.

        Per-source breakdown activates only when more than one source is present. Cloned members
        inherit the current device and eval/train mode from ``self.collections``.
        """
        self._updated_source_views.clear()
        self._source_entries.clear()
        self._source_collections.clear()
        self.sources = tuple(sources) if len(sources) > 1 else ()
        self._known_sources = frozenset(self.sources)
        if not self.sources:
            return
        for task_name, views in self.collections.items():
            for view, collection in views.items():
                members = {
                    alias: metric
                    for alias, metric in collection.items(copy_state=False)
                    if not is_native_plot(metric) and not isinstance(metric, ClasswiseWrapper)
                }
                if members:
                    self._source_collections[task_name, view] = {
                        source: _fresh_collection(task_name, members) for source in self.sources
                    }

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

    def source_metric_entries(self) -> dict[str, tuple[str, str]]:
        """Return ``logged_key -> (source, metric_path)`` for published per-source scalars."""
        return dict(self._source_entries)

    def source_metric_keys(self) -> set[str]:
        """Return logged keys produced by per-source scalar metrics."""
        return set(self._source_entries)

    def group_batch_sources(self, batch: Batch) -> SourceGroups | None:
        """Validate and group ``batch.meta['_source']`` positions once when per-source tracking is active."""
        if not self._source_collections:
            return None
        raw_sources = batch.meta.get(SOURCE_COLUMN)
        if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
            raise DataError(
                f"Split '{self.stage}': expected sequence meta['{SOURCE_COLUMN}'] for per-source metrics, "
                f"got {type(raw_sources).__name__}."
            )
        if len(raw_sources) != len(batch):
            raise DataError(
                f"Split '{self.stage}': meta['{SOURCE_COLUMN}'] has length {len(raw_sources)}, "
                f"expected batch size {len(batch)}."
            )
        row_sources: list[str] = []
        indices_by_source: dict[str, list[int]] = {}
        for idx, raw_src in enumerate(raw_sources):
            src = str(raw_src)
            if src not in self._known_sources:
                raise DataError(
                    f"Split '{self.stage}': unknown source {src!r} in meta['{SOURCE_COLUMN}']; "
                    f"expected one of {list(self.sources)}."
                )
            row_sources.append(src)
            indices_by_source.setdefault(src, []).append(idx)
        return row_sources, indices_by_source

    @torch.no_grad()
    def update(
        self,
        name: str,
        task: Task,
        output: ModelOutput,
        batch: Batch,
        *,
        source_groups: SourceGroups | None = None,
    ) -> None:
        resolved_groups = source_groups if source_groups is not None else self.group_batch_sources(batch)
        for view, collection in self.collections.get(name, {}).items():
            prepared = task.metric_inputs(output, batch, self.stage, view=view)
            if prepared is None:
                continue
            collection.update(prepared.preds, prepared.target)
            self._updated_views[name, view] = task.target_info.classes if view is None else None
            src_collections = self._source_collections.get((name, view))
            if resolved_groups is None or not src_collections:
                continue
            positions_by_source = self._resolve_positions(
                name=name,
                view=view,
                batch_size=len(batch),
                preds=prepared.preds,
                target=prepared.target,
                row_indices=prepared.row_indices,
                source_groups=resolved_groups,
            )
            ignore_index = task.target_info.ignore_index if view is None else None
            # Isolate CPU RNG so stochastic metrics (e.g. BootStrapper) do not perturb overall updates.
            with torch.random.fork_rng(devices=[]):
                for src, idxs in positions_by_source.items():
                    sub_preds, sub_target = prepared.preds[idxs], prepared.target[idxs]
                    if (
                        ignore_index is not None
                        and not sub_target.is_floating_point()
                        and not (sub_target != ignore_index).any()
                    ):
                        continue
                    src_collections[src].update(sub_preds, sub_target)
                    self._updated_source_views.add((src, name, view))

    def _resolve_positions(
        self,
        *,
        name: str,
        view: str | None,
        batch_size: int,
        preds: torch.Tensor,
        target: torch.Tensor,
        row_indices: torch.Tensor | None,
        source_groups: SourceGroups,
    ) -> dict[str, list[int]]:
        row_sources, indices_by_source = source_groups
        if row_indices is None:
            if preds.ndim == 0 or preds.shape[0] != batch_size or target.ndim == 0 or target.shape[0] != batch_size:
                view_label = view or "default"
                raise DataError(
                    f"Split '{self.stage}', task '{name}' (view '{view_label}'): metric tensors must match "
                    f"batch size {batch_size} or return row_indices (got preds={tuple(preds.shape)}, "
                    f"target={tuple(target.shape)})."
                )
            return indices_by_source
        positions: dict[str, list[int]] = {}
        for pos, row_idx in enumerate(row_indices.tolist()):
            positions.setdefault(row_sources[row_idx], []).append(pos)
        return positions

    def compute(self) -> MetricResults:
        results = MetricResults(self._task_log_keys)
        self._source_entries.clear()
        scalar_entries: list[tuple[str, str | None, str, dict[str, MetricCollection]]] = []
        for name, views in self.collections.items():
            for view, collection in views.items():
                if (name, view) not in self._updated_views:
                    continue
                classes = self._updated_views[name, view]
                src_collections = self._source_collections.get((name, view))
                for alias, metric in collection.items(copy_state=False):
                    is_scalar = results.collect(f"{self.stage}/{name}/{alias}", metric, classes=classes)
                    if is_scalar and src_collections:
                        scalar_entries.append((name, view, alias, src_collections))
        self._class_keys.update(results.class_series)

        # Compute per-source scalars after all overall metrics so stochastic compute() cannot perturb overall RNG.
        for name, view, alias, src_collections in scalar_entries:
            for src in self.sources:
                if (src, name, view) not in self._updated_source_views or alias not in src_collections[src]:
                    continue
                entries = results.collect_scalars(
                    f"{self.stage}/source/{_escape_source_key(src)}/{name}/{alias}",
                    src_collections[src][alias],
                    series_title=f"{name}/{alias}",
                    series_name=f"{self.stage}/{src}",
                )
                for key, metric_path in entries:
                    self._source_entries[key] = (src, metric_path)
        return results

    def reset(self) -> None:
        for name, view in self._updated_views:
            self.collections[name][view].reset()
        self._updated_views.clear()
        for src, name, view in self._updated_source_views:
            self._source_collections[name, view][src].reset()
        self._updated_source_views.clear()
        self._task_log_keys.clear()
