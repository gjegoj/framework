"""Callback printing compact dataset summary tables and uploading interactive mlviz HTML reports."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import override

import lightning
import numpy as np
from lightning.pytorch.callbacks import Callback
from rich import get_console
from rich.table import Table
from rich.text import Text

from mlfw.callbacks.registry import callback_registry
from mlfw.core import (
    CategoryData,
    ConfigError,
    DatasetStatistics,
    HtmlTracker,
    IdentityData,
    NumericData,
    SliceStatistics,
    TaskData,
)
from mlviz import (
    CategoryStats,
    DatasetReport,
    IdentityStats,
    NumericStats,
    SummarySlice,
    TargetStats,
    render_summary_html,
    summarize_slice_tasks,
)

log = logging.getLogger(__name__)

_DEFAULT_HEADER_STYLE = "bold #61afef"


def _convert_slice(
    raw: SliceStatistics,
    *,
    train_ids_by_task: Mapping[str, frozenset[str]],
    include_tasks: bool = True,
) -> SummarySlice:
    if not include_tasks:
        return SummarySlice(splits=dict(raw.splits), tasks={})

    tasks: dict[str, dict[str, TargetStats]] = {}
    for task_name, per_split in raw.tasks.items():
        if not per_split:
            continue
        first = next(iter(per_split.values()))
        converted: dict[str, TargetStats] = {}
        if isinstance(first, CategoryData):
            for split_name, item in per_split.items():
                if isinstance(item, CategoryData):
                    converted[split_name] = CategoryStats(
                        counts=item.counts,
                        total=item.total,
                        missing=item.missing,
                        unit=item.unit,
                    )
        elif isinstance(first, NumericData):
            shared_range = _shared_numeric_range(per_split)
            for split_name, item in per_split.items():
                if isinstance(item, NumericData):
                    converted[split_name] = NumericStats.from_values(item.values, value_range=shared_range)
        elif isinstance(first, IdentityData):
            train_ids = train_ids_by_task.get(task_name)
            freq_range = _shared_identity_freq_range(per_split)
            for split_name, item in per_split.items():
                if isinstance(item, IdentityData):
                    converted[split_name] = IdentityStats.from_ids(
                        item.ids,
                        train_ids=None if split_name == "train" else train_ids,
                        value_range=freq_range,
                    )
        tasks[task_name] = converted
    return SummarySlice(splits=dict(raw.splits), tasks=tasks)


def _shared_numeric_range(per_split: Mapping[str, TaskData]) -> tuple[float, float] | None:
    low = math.inf
    high = -math.inf
    for item in per_split.values():
        if not isinstance(item, NumericData):
            continue
        arr = np.asarray(item.values, dtype=np.float64).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        low = min(low, float(finite.min()))
        high = max(high, float(finite.max()))
    if not math.isfinite(low) or not math.isfinite(high):
        return None
    return (low, high)


def _shared_identity_freq_range(per_split: Mapping[str, TaskData]) -> tuple[float, float] | None:
    low = math.inf
    high = -math.inf
    for item in per_split.values():
        if not isinstance(item, IdentityData) or not item.ids:
            continue
        counts: dict[str, int] = {}
        for identity in item.ids:
            counts[identity] = counts.get(identity, 0) + 1
        vals = counts.values()
        low = min(low, float(min(vals)))
        high = max(high, float(max(vals)))
    if not math.isfinite(low) or not math.isfinite(high):
        return None
    return (low, high)


def build_dataset_report(
    name: str,
    stats: DatasetStatistics,
    *,
    include_source_tasks: bool = True,
) -> DatasetReport:
    """Convert raw statistics into an ``mlviz.DatasetReport`` using overall train IDs for leak checks."""
    train_ids_by_task: dict[str, frozenset[str]] = {}
    for task_name, per_split in stats.overall.tasks.items():
        train_item = per_split.get("train")
        if isinstance(train_item, IdentityData):
            train_ids_by_task[task_name] = frozenset(train_item.ids)

    overall = _convert_slice(stats.overall, train_ids_by_task=train_ids_by_task, include_tasks=True)
    by_source = {
        src: _convert_slice(
            src_slice,
            train_ids_by_task=train_ids_by_task,
            include_tasks=include_source_tasks,
        )
        for src, src_slice in stats.by_source.items()
    }
    return DatasetReport(name=name, overall=overall, by_source=by_source)


def _format_int(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    return f"{value:,}"


def _format_share(part: int, whole: int) -> str:
    return f"{(part / whole) * 100:.1f}%" if whole > 0 else "0.0%"


def render_dataset_summary(
    report: DatasetReport,
    *,
    single_source: str | None = None,
    header_style: str = _DEFAULT_HEADER_STYLE,
) -> Table:
    """Build one compact ``Dataset`` table showing rows across sources and splits."""
    split_names = list(report.overall.splits)
    grand_total = sum(report.overall.splits.values())

    table = Table(title="Dataset", show_header=True, header_style=header_style, border_style="dim")
    table.add_column("Source")
    for split_name in split_names:
        table.add_column(Text(split_name), justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Share", justify="right")

    total_cells = [
        Text(f"{_format_int(report.overall.splits[sp])} ({_format_share(report.overall.splits[sp], grand_total)})")
        for sp in split_names
    ]
    total_share = "100%" if grand_total > 0 else "0.0%"

    if report.by_source:
        for source_name, src_slice in report.by_source.items():
            src_total = sum(src_slice.splits.values())
            row_cells = [
                Text("0", style="dim") if (val := src_slice.splits.get(sp, 0)) == 0 else Text(_format_int(val))
                for sp in split_names
            ]
            table.add_row(
                Text(source_name),
                *row_cells,
                Text(_format_int(src_total)),
                Text(_format_share(src_total, grand_total)),
            )
        table.add_section()
        table.add_row(
            Text("Total", style="bold"),
            *(Text(cell.plain, style="bold") for cell in total_cells),
            Text(_format_int(grand_total), style="bold"),
            Text(total_share, style="bold"),
        )
    else:
        table.add_row(
            Text(single_source or "all"),
            *total_cells,
            Text(_format_int(grand_total)),
            Text(total_share),
        )
    return table


@callback_registry.register("dataset_summary")
class DatasetSummary(Callback):
    """Print compact dataset tables once before fitting and upload interactive HTML to ``HtmlTracker`` destinations.

    Errors during collection, rendering, or upload warn and never interrupt training.

    Args:
        include_masks (bool): When ``True``, decode segmentation masks once per row to compute pixel class
            histograms. Defaults to ``False`` to avoid reading mask files before training starts.
        title (str): Report prefix used for tracker grouping (logged as ``f"{title}/summary"``).
            Defaults to ``"dataset"``.
    """

    def __init__(self, *, include_masks: bool = False, title: str = "dataset") -> None:
        super().__init__()
        if not isinstance(include_masks, bool):
            raise ConfigError(f"dataset_summary.include_masks must be a bool, got {include_masks!r}.")
        if not isinstance(title, str) or not title.strip():
            raise ConfigError(f"dataset_summary.title must be a nonblank string, got {title!r}.")
        self._include_masks = include_masks
        self._title = title.strip()
        self._report_name: str = self._title
        self._collect_stats: Callable[[], DatasetStatistics] | None = None
        self._has_html_tracker = True
        self._emitted = False

    @property
    def include_masks(self) -> bool:
        """Whether segmentation mask files should be decoded for pixel class statistics."""
        return self._include_masks

    def attach(
        self,
        *,
        report_name: str,
        collect_stats: Callable[[], DatasetStatistics],
        has_html_tracker: bool = True,
    ) -> None:
        """Attach the report title, pre-bound statistics collector, and HTML destination flag."""
        self._report_name = report_name
        self._collect_stats = collect_stats
        self._has_html_tracker = has_html_tracker

    @override
    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        del pl_module
        if not trainer.is_global_zero or self._emitted or self._collect_stats is None:
            return
        self._emitted = True
        try:
            stats = self._collect_stats()
            if stats.skipped_masks:
                log.info(
                    "DatasetSummary skipped mask pixel stats for %s (set include_masks=True to compute).",
                    ", ".join(stats.skipped_masks),
                )
            if stats.skipped_tasks:
                log.warning(
                    "DatasetSummary skipped unsupported tasks: %s.",
                    ", ".join(stats.skipped_tasks),
                )
            report = build_dataset_report(
                self._report_name,
                stats,
                include_source_tasks=self._has_html_tracker,
            )
        except Exception as exc:
            log.warning("DatasetSummary failed: %s", exc)
            return

        try:
            self._emit_console_summary(report, single_source=stats.single_source)
        except Exception as exc:
            log.warning("DatasetSummary failed to render console summary: %s", exc)

        if self._has_html_tracker:
            self._upload_html(trainer, report)

    def _emit_console_summary(self, report: DatasetReport, *, single_source: str | None) -> None:
        table = render_dataset_summary(report, single_source=single_source)
        if any(getattr(handler, "supports_renderable", False) for handler in logging.getLogger().handlers):
            log.info("", extra={"renderable": table})
        else:
            get_console().print(table)
        for task_name, ov in summarize_slice_tasks(report.overall).items():
            if ov.severity in ("warn", "bad"):
                issues = ", ".join(alert.text for alert in ov.alerts if alert.level != "ok")
                log.warning("DatasetSummary [%s]: %s", task_name, issues)

    def _upload_html(self, trainer: lightning.Trainer, report: DatasetReport) -> None:
        trackers = [logger for logger in trainer.loggers if isinstance(logger, HtmlTracker)]
        if not trackers:
            return
        try:
            page_html = render_summary_html(report)
        except Exception as exc:
            log.warning("DatasetSummary failed to render HTML: %s", exc)
            return
        for tracker in trackers:
            try:
                tracker.log_html(f"{self._title}/summary", "summary", page_html, step=0)
            except Exception as exc:
                log.warning("DatasetSummary failed to upload HTML to %s: %s", type(tracker).__name__, exc)
