"""Standalone dataset statistics model and self-contained interactive HTML summary report."""

from __future__ import annotations

import html as html_escape
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, assert_never

import numpy as np

from mlviz.html import _read_asset, _safe_json_for_script
from mlviz.palette import field_palette

type StatsUnit = Literal["samples", "labels", "pixels"]
type AlertLevel = Literal["ok", "warn", "bad"]

_VALID_UNITS: Final[frozenset[str]] = frozenset({"samples", "labels", "pixels"})
_CANONICAL_SPLIT_COLORS: Final[dict[str, str]] = {
    "train": "#4f8ff7",
    "val": "#34d399",
    "test": "#f59e0b",
}
_DEFAULT_NUMERIC_BINS: Final = 20
_DEFAULT_IDENTITY_BINS: Final = 15


def _require_nonneg_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer; got {value!r}.")
    return value


def _require_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number; got {value!r}.")
    return float(value)


def _validate_value_range(value_range: tuple[float, float] | None) -> tuple[float, float] | None:
    if value_range is None:
        return None
    lo = _require_finite_float(value_range[0], field_name="value_range[0]")
    hi = _require_finite_float(value_range[1], field_name="value_range[1]")
    if lo > hi:
        raise ValueError(f"value_range must satisfy lo <= hi; got ({lo}, {hi}).")
    return (lo, hi)


def _validate_histogram(bin_edges: tuple[float, ...], hist: tuple[int, ...], *, context: str) -> None:
    if not hist:
        if bin_edges:
            raise ValueError(f"{context}: bin_edges must be empty when hist is empty.")
        return
    if len(bin_edges) != len(hist) + 1:
        raise ValueError(
            f"{context}: expected len(bin_edges) == len(hist) + 1 ({len(hist) + 1}), got {len(bin_edges)}."
        )
    for idx, edge in enumerate(bin_edges):
        _require_finite_float(edge, field_name=f"{context}.bin_edges[{idx}]")
    for idx, count in enumerate(hist):
        _require_nonneg_int(count, field_name=f"{context}.hist[{idx}]")


def _fmt_int(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    return f"{value:,}"


def _fmt_num(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    abs_val = abs(value)
    if abs_val > 0 and (abs_val < 1e-3 or abs_val >= 1e5):
        return f"{value:.2e}"
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


@dataclass(frozen=True, slots=True)
class CategoryStats:
    """Distribution of discrete labels or mask pixels within a single split.

    Args:
        counts (Mapping[str, int]): Ordered ``label -> count`` mapping (zero counts kept visible).
        total (int): Total samples (for single-label/multilabel) or pixels (for masks) represented.
        missing (int): Ignored or blank entries excluded from ``counts``. Defaults to ``0``.
        unit (StatsUnit): Measurement unit (``"samples"``, ``"labels"``, or ``"pixels"``).
    """

    counts: Mapping[str, int]
    total: int
    missing: int = 0
    unit: StatsUnit = "samples"

    def __post_init__(self) -> None:
        if self.unit not in _VALID_UNITS:
            raise ValueError(f"CategoryStats.unit must be one of {sorted(_VALID_UNITS)}; got {self.unit!r}.")
        _require_nonneg_int(self.total, field_name="CategoryStats.total")
        _require_nonneg_int(self.missing, field_name="CategoryStats.missing")
        normalized: dict[str, int] = {}
        for label, count in self.counts.items():
            if not isinstance(label, str) or not label:
                raise ValueError(f"CategoryStats class labels must be non-empty strings; got {label!r}.")
            normalized[label] = _require_nonneg_int(count, field_name=f"CategoryStats.counts[{label!r}]")
        object.__setattr__(self, "counts", normalized)


@dataclass(frozen=True, slots=True)
class NumericStats:
    """Five-number summary, moments, and histogram for a continuous target column."""

    count: int
    missing: int = 0
    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    maximum: float | None = None
    bin_edges: tuple[float, ...] = ()
    hist: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_nonneg_int(self.count, field_name="NumericStats.count")
        _require_nonneg_int(self.missing, field_name="NumericStats.missing")
        for attr in ("mean", "std", "minimum", "q25", "median", "q75", "maximum"):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, _require_finite_float(val, field_name=f"NumericStats.{attr}"))
        _validate_histogram(self.bin_edges, self.hist, context="NumericStats")

    @classmethod
    def from_values(
        cls,
        values: Sequence[float] | np.ndarray[Any, Any],
        *,
        total_rows: int | None = None,
        num_bins: int = _DEFAULT_NUMERIC_BINS,
        value_range: tuple[float, float] | None = None,
    ) -> NumericStats:
        """Compute summary statistics and histogram from raw numeric values (ignoring ``NaN``/``Inf``)."""
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
            raise ValueError(f"num_bins must be a positive integer; got {num_bins!r}.")
        checked_range = _validate_value_range(value_range)

        array = np.asarray(values, dtype=np.float64).reshape(-1)
        finite = array[np.isfinite(array)]
        count = int(finite.size)
        if total_rows is not None:
            checked_total = _require_nonneg_int(total_rows, field_name="total_rows")
            if checked_total < count:
                raise ValueError(f"total_rows ({checked_total}) cannot be less than finite count ({count}).")
            missing = checked_total - count
        else:
            missing = int(array.size - count)

        if count == 0:
            return cls(count=0, missing=missing)

        q0, q25, q50, q75, q100 = (float(edge) for edge in np.percentile(finite, [0, 25, 50, 75, 100]))
        mean = float(finite.mean())
        std = float(finite.std(ddof=1)) if count > 1 else 0.0
        lo, hi = checked_range if checked_range is not None else (q0, q100)
        if lo == hi:
            bin_edges: tuple[float, ...] = (lo, hi)
            hist: tuple[int, ...] = (int(np.sum(finite == lo)),)
        else:
            counts, edges = np.histogram(finite, bins=num_bins, range=(lo, hi))
            bin_edges = tuple(float(edge) for edge in edges)
            hist = tuple(int(bucket) for bucket in counts)
        return cls(
            count=count,
            missing=missing,
            mean=mean,
            std=std,
            minimum=q0,
            q25=q25,
            median=q50,
            q75=q75,
            maximum=q100,
            bin_edges=bin_edges,
            hist=hist,
        )


@dataclass(frozen=True, slots=True)
class IdentityStats:
    """Compact summary for high-cardinality open-set identity columns."""

    rows: int
    unique_ids: int
    overlap_with_train: int | None = None
    per_id_min: int = 0
    per_id_median: float = 0.0
    per_id_max: int = 0
    bin_edges: tuple[float, ...] = ()
    hist: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_nonneg_int(self.rows, field_name="IdentityStats.rows")
        _require_nonneg_int(self.unique_ids, field_name="IdentityStats.unique_ids")
        if self.overlap_with_train is not None:
            _require_nonneg_int(self.overlap_with_train, field_name="IdentityStats.overlap_with_train")
        _require_nonneg_int(self.per_id_min, field_name="IdentityStats.per_id_min")
        object.__setattr__(
            self,
            "per_id_median",
            _require_finite_float(self.per_id_median, field_name="IdentityStats.per_id_median"),
        )
        _require_nonneg_int(self.per_id_max, field_name="IdentityStats.per_id_max")
        _validate_histogram(self.bin_edges, self.hist, context="IdentityStats")

    @classmethod
    def from_ids(
        cls,
        ids: Iterable[str],
        *,
        train_ids: Iterable[str] | None = None,
        num_bins: int = _DEFAULT_IDENTITY_BINS,
        value_range: tuple[float, float] | None = None,
    ) -> IdentityStats:
        """Summarize identity counts, sample-per-ID spread, and optional train-split overlap leak."""
        if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
            raise ValueError(f"num_bins must be a positive integer; got {num_bins!r}.")
        checked_range = _validate_value_range(value_range)

        counter = Counter(ids)
        rows = sum(counter.values())
        unique_ids = len(counter)
        if train_ids is None:
            overlap: int | None = None
        else:
            train_set = train_ids if isinstance(train_ids, (set, frozenset)) else set(train_ids)
            overlap = len(counter.keys() & train_set)
        if unique_ids == 0:
            return cls(rows=0, unique_ids=0, overlap_with_train=overlap)

        frequencies = np.asarray(list(counter.values()), dtype=np.int64)
        per_id_min = int(frequencies.min())
        per_id_median = float(np.median(frequencies))
        per_id_max = int(frequencies.max())
        lo, hi = checked_range if checked_range is not None else (float(per_id_min), float(per_id_max))
        if lo == hi:
            bin_edges: tuple[float, ...] = (lo, hi)
            hist: tuple[int, ...] = (int(np.sum(frequencies == lo)),)
        else:
            bins = min(num_bins, max(1, int(hi - lo) + 1))
            counts, edges = np.histogram(frequencies, bins=bins, range=(lo, hi))
            bin_edges = tuple(float(edge) for edge in edges)
            hist = tuple(int(bucket) for bucket in counts)
        return cls(
            rows=rows,
            unique_ids=unique_ids,
            overlap_with_train=overlap,
            per_id_min=per_id_min,
            per_id_median=per_id_median,
            per_id_max=per_id_max,
            bin_edges=bin_edges,
            hist=hist,
        )


type TargetStats = CategoryStats | NumericStats | IdentityStats


@dataclass(frozen=True, slots=True)
class TaskAlert:
    """One concise status badge or warning produced for a task overview row."""

    text: str
    level: AlertLevel


@dataclass(frozen=True, slots=True)
class TaskOverview:
    """Single source of truth summarizing one task across splits for Rich and HTML views."""

    kind: str
    severity: AlertLevel
    details: str
    alerts: tuple[TaskAlert, ...] = ()


@dataclass(frozen=True, slots=True)
class SummarySlice:
    """Split sizes and per-task statistics for either the whole dataset or one source."""

    splits: Mapping[str, int]
    tasks: Mapping[str, Mapping[str, TargetStats]]

    def __post_init__(self) -> None:
        normalized_splits: dict[str, int] = {}
        for split_name, count in self.splits.items():
            if not isinstance(split_name, str) or not split_name:
                raise ValueError(f"SummarySlice split names must be non-empty strings; got {split_name!r}.")
            normalized_splits[split_name] = _require_nonneg_int(
                count, field_name=f"SummarySlice.splits[{split_name!r}]"
            )
        object.__setattr__(self, "splits", normalized_splits)
        object.__setattr__(self, "tasks", {name: dict(per_split) for name, per_split in self.tasks.items()})


@dataclass(frozen=True, slots=True)
class DatasetReport:
    """Complete dataset summary with overall statistics and optional per-source breakdowns."""

    name: str
    overall: SummarySlice
    by_source: Mapping[str, SummarySlice] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"DatasetReport.name must be a non-empty string; got {self.name!r}.")
        copied_sources = dict(self.by_source)
        object.__setattr__(self, "by_source", copied_sources)
        _validate_report_homogeneity(self)


def _stats_kind(stats: TargetStats) -> str:
    if isinstance(stats, CategoryStats):
        return "category"
    if isinstance(stats, NumericStats):
        return "numeric"
    if isinstance(stats, IdentityStats):
        return "identity"
    assert_never(stats)


def _validate_report_homogeneity(report: DatasetReport) -> None:
    slices = [report.overall, *report.by_source.values()]
    task_names: dict[str, None] = {}
    for item in slices:
        task_names.update(dict.fromkeys(item.tasks))
    for task_name in task_names:
        kind: str | None = None
        unit: StatsUnit | None = None
        for item in slices:
            per_split = item.tasks.get(task_name)
            if not per_split:
                continue
            for stats in per_split.values():
                item_kind = _stats_kind(stats)
                if kind is None:
                    kind = item_kind
                elif kind != item_kind:
                    raise ValueError(f"Task {task_name!r} mixes stats kinds {kind!r} and {item_kind!r}.")
                if isinstance(stats, CategoryStats):
                    if unit is None:
                        unit = stats.unit
                    elif unit != stats.unit:
                        raise ValueError(f"Task {task_name!r} mixes CategoryStats units {unit!r} and {stats.unit!r}.")


def summarize_slice_tasks(item: SummarySlice) -> dict[str, TaskOverview]:
    """Compute consistent per-task overview facts shared by terminal Rich tables and the HTML viewer."""
    overviews: dict[str, TaskOverview] = {}
    for task_name, per_split in item.tasks.items():
        if not per_split:
            continue
        overviews[task_name] = _summarize_one_task(per_split)
    return overviews


def _summarize_one_task(per_split: Mapping[str, TargetStats]) -> TaskOverview:
    first = next(iter(per_split.values()))
    if isinstance(first, CategoryStats):
        return _summarize_category_task(first.unit, per_split)
    if isinstance(first, NumericStats):
        return _summarize_numeric_task(per_split)
    return _summarize_identity_task(per_split)


def _summarize_category_task(unit: StatsUnit, per_split: Mapping[str, TargetStats]) -> TaskOverview:
    kind = "multilabel" if unit == "labels" else ("mask" if unit == "pixels" else "category")
    totals: dict[str, int] = {}
    missing = 0
    for stats in per_split.values():
        assert isinstance(stats, CategoryStats)
        missing += stats.missing
        for label, count in stats.counts.items():
            totals[label] = totals.get(label, 0) + count

    details_parts = [f"{len(totals)} classes"]
    positives = [c for c in totals.values() if c > 0]
    if len(positives) >= 2:
        ratio = max(positives) / min(positives)
        if ratio >= 1.05:
            details_parts.append(f"max/min {ratio:.1f}x")

    alerts: list[TaskAlert] = []
    train_stats = per_split.get("train")
    if isinstance(train_stats, CategoryStats):
        unseen_train = sum(1 for label in totals if train_stats.counts.get(label, 0) == 0)
        if unseen_train > 0:
            alerts.append(TaskAlert(f"{unseen_train} unseen in train", "warn"))
    else:
        unseen = sum(1 for count in totals.values() if count == 0)
        if unseen > 0:
            alerts.append(TaskAlert(f"{unseen} unseen", "warn"))
    if missing > 0:
        alerts.append(TaskAlert(f"{_fmt_int(missing)} ignored", "warn"))
    return TaskOverview(
        kind=kind,
        severity="warn" if alerts else "ok",
        details=" · ".join(details_parts),
        alerts=tuple(alerts),
    )


def _summarize_numeric_task(per_split: Mapping[str, TargetStats]) -> TaskOverview:
    numeric_items = [(split, st) for split, st in per_split.items() if isinstance(st, NumericStats)]
    missing = sum(st.missing for _, st in numeric_items)
    mins = [st.minimum for _, st in numeric_items if st.minimum is not None]
    maxs = [st.maximum for _, st in numeric_items if st.maximum is not None]
    train_num = per_split.get("train")
    ref_split = ""
    ref_stats: NumericStats | None = None
    if isinstance(train_num, NumericStats) and train_num.count > 0:
        ref_split, ref_stats = "train", train_num
    else:
        ref_pair = next(((s, st) for s, st in numeric_items if st.count > 0), None)
        if ref_pair is not None:
            ref_split, ref_stats = ref_pair
    if mins and maxs and ref_stats is not None:
        details = f"{_fmt_num(min(mins))}-{_fmt_num(max(maxs))} · {ref_split} med {_fmt_num(ref_stats.median)}"
    else:
        details = "No finite values"
    alerts = [TaskAlert(f"{_fmt_int(missing)} missing", "warn")] if missing > 0 else []
    return TaskOverview(kind="numeric", severity="warn" if alerts else "ok", details=details, alerts=tuple(alerts))


def _summarize_identity_task(per_split: Mapping[str, TargetStats]) -> TaskOverview:
    identity_items = [(split, st) for split, st in per_split.items() if isinstance(st, IdentityStats)]
    details = " · ".join(f"{split} {_fmt_int(st.unique_ids)}" for split, st in identity_items) + " unique IDs"
    checked = [(split, st.overlap_with_train) for split, st in identity_items if st.overlap_with_train is not None]
    if not checked:
        return TaskOverview(kind="open-set", severity="ok", details=details)
    leaked = [(split, ov) for split, ov in checked if ov > 0]
    if leaked:
        text = "Train overlap: " + ", ".join(f"{split}: {_fmt_int(ov)}" for split, ov in leaked)
        return TaskOverview(kind="open-set", severity="bad", details=details, alerts=(TaskAlert(text, "bad"),))
    return TaskOverview(kind="open-set", severity="ok", details=details, alerts=(TaskAlert("No overlap", "ok"),))


def _resolve_split_order(report: DatasetReport) -> list[str]:
    ordered: dict[str, None] = dict.fromkeys(report.overall.splits)
    for source_slice in report.by_source.values():
        ordered.update(dict.fromkeys(source_slice.splits))
    return list(ordered)


def _resolve_split_colors(split_order: Sequence[str]) -> dict[str, str]:
    custom = [split for split in split_order if split not in _CANONICAL_SPLIT_COLORS]
    custom_palette = field_palette("mlviz.split", custom) if custom else {}
    return {
        split: _CANONICAL_SPLIT_COLORS[split] if split in _CANONICAL_SPLIT_COLORS else custom_palette[split]
        for split in split_order
    }


def _collect_task_meta(report: DatasetReport) -> list[dict[str, Any]]:
    slices = [report.overall, *report.by_source.values()]
    task_names: dict[str, None] = {}
    for item in slices:
        task_names.update(dict.fromkeys(item.tasks))

    tasks_meta: list[dict[str, Any]] = []
    for task_name in task_names:
        all_stats = [
            stats for item in slices if (per_split := item.tasks.get(task_name)) for stats in per_split.values()
        ]
        if not all_stats:
            continue
        first = all_stats[0]
        kind = _stats_kind(first)
        group, sep, short_label = task_name.partition("/")
        entry: dict[str, Any] = {
            "name": task_name,
            "kind": kind,
            "group": group if sep else None,
            "short_label": short_label if sep else task_name,
        }
        if isinstance(first, CategoryStats):
            seen_classes: dict[str, None] = {}
            for stats in all_stats:
                if isinstance(stats, CategoryStats):
                    seen_classes.update(dict.fromkeys(stats.counts))
            classes = list(seen_classes)
            entry["unit"] = first.unit
            entry["classes"] = classes
            entry["class_colors"] = field_palette(task_name, classes)
        tasks_meta.append(entry)
    return tasks_meta


def _serialize_stats(stats: TargetStats) -> dict[str, Any]:
    if isinstance(stats, CategoryStats):
        return {
            "total": stats.total,
            "missing": stats.missing,
            "counts": dict(stats.counts),
        }
    if isinstance(stats, NumericStats):
        return {
            "count": stats.count,
            "missing": stats.missing,
            "mean": stats.mean,
            "std": stats.std,
            "min": stats.minimum,
            "q25": stats.q25,
            "median": stats.median,
            "q75": stats.q75,
            "max": stats.maximum,
            "bin_edges": list(stats.bin_edges),
            "hist": list(stats.hist),
        }
    if isinstance(stats, IdentityStats):
        return {
            "rows": stats.rows,
            "unique_ids": stats.unique_ids,
            "overlap_with_train": stats.overlap_with_train,
            "per_id_min": stats.per_id_min,
            "per_id_median": stats.per_id_median,
            "per_id_max": stats.per_id_max,
            "bin_edges": list(stats.bin_edges),
            "hist": list(stats.hist),
        }
    assert_never(stats)


def _serialize_slice(item: SummarySlice) -> dict[str, Any]:
    overviews = summarize_slice_tasks(item)
    return {
        "splits": dict(item.splits),
        "total_rows": sum(item.splits.values()),
        "tasks": {
            task_name: {split: _serialize_stats(stats) for split, stats in per_split.items()}
            for task_name, per_split in item.tasks.items()
        },
        "overviews": {
            task_name: {
                "kind": ov.kind,
                "severity": ov.severity,
                "details": ov.details,
                "alerts": [{"text": alert.text, "level": alert.level} for alert in ov.alerts],
            }
            for task_name, ov in overviews.items()
        },
    }


def build_summary_payload(report: DatasetReport, *, title: str | None = None) -> dict[str, Any]:
    """Serialize a ``DatasetReport`` into the strictly JSON-safe payload for the summary HTML viewer."""
    split_order = _resolve_split_order(report)
    split_colors = _resolve_split_colors(split_order)
    source_names = list(report.by_source)
    source_colors = field_palette("mlviz.source", source_names) if source_names else {}

    return {
        "title": title if title is not None else report.name,
        "split_order": split_order,
        "split_colors": split_colors,
        "tasks": _collect_task_meta(report),
        "overall": _serialize_slice(report.overall),
        "sources": [
            {
                "name": name,
                "color": source_colors[name],
                "slice": _serialize_slice(item),
            }
            for name, item in report.by_source.items()
        ],
    }


def render_summary_html(report: DatasetReport, *, title: str | None = None) -> str:
    """Render a ``DatasetReport`` as a single self-contained HTML5 document with zero external requests."""
    payload = build_summary_payload(report, title=title)
    css = _read_asset("summary.css")
    js = _read_asset("summary.js")
    data_json = _safe_json_for_script(payload)
    escaped_title = html_escape.escape(str(payload["title"]))
    return (
        "<!doctype html>\n"
        '<html lang="en" data-theme="dark">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escaped_title} — mlviz summary</title>\n"
        f"<style>\n{css}\n</style>\n"
        "</head>\n"
        "<body>\n"
        '<div id="mlviz-summary-root" class="summary-shell"></div>\n'
        f'<script id="mlviz-summary-data" type="application/json">{data_json}</script>\n'
        f"<script>\n{js}\n</script>\n"
        "</body>\n"
        "</html>\n"
    )


def save_summary_html(report: DatasetReport, path: str | Path, *, title: str | None = None) -> Path:
    """Render a ``DatasetReport`` to HTML and write it to ``path``, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_summary_html(report, title=title), encoding="utf-8")
    return target
