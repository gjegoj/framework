"""Unit tests for mlfw.callbacks.dataset_summary."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rich.console import Console
from unit.pipeline.test_build import make_config

from mlfw.callbacks import DatasetSummary
from mlfw.callbacks.dataset_summary import build_dataset_report, render_dataset_summary
from mlfw.config import ComponentConfig
from mlfw.core import (
    CategoryData,
    ConfigError,
    DatasetStatistics,
    HtmlTracker,
    IdentityData,
    NumericData,
    SliceStatistics,
)
from mlfw.pipeline.build import build_experiment
from mlviz import IdentityStats, NumericStats


class _HtmlOnlyLogger(HtmlTracker):
    def __init__(self, *, fail: bool = False) -> None:
        self.pages: list[tuple[str, str, str, int]] = []
        self._fail = fail

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        if self._fail:
            raise RuntimeError("upload boom")
        self.pages.append((title, series, html, step))


class _CaptureHandler(logging.Handler):
    supports_renderable = True

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _sample_stats() -> DatasetStatistics:
    overall = SliceStatistics(
        splits={"train": 4, "val": 2},
        tasks={
            "species": {
                "train": CategoryData(counts={"cat": 3, "dog": 1}, total=4, missing=0, unit="samples"),
                "val": CategoryData(counts={"cat": 2, "dog": 0}, total=2, missing=0, unit="samples"),
            },
            "age": {
                "train": NumericData(values=np.array([1.0, 2.0, 9.0, 10.0])),
                "val": NumericData(values=np.array([3.0, float("nan")])),
            },
            "pid": {
                "train": IdentityData(ids=("p1", "p1", "p2", "q")),
                "val": IdentityData(ids=("q", "p4")),
            },
        },
    )
    by_source = {
        "a": SliceStatistics(
            splits={"train": 2, "val": 1},
            tasks={
                "age": {
                    "train": NumericData(values=np.array([1.0, 9.0])),
                    "val": NumericData(values=np.array([3.0])),
                },
                "pid": {"train": IdentityData(ids=("p1", "q")), "val": IdentityData(ids=("p4",))},
            },
        ),
        "b": SliceStatistics(
            splits={"train": 2, "val": 1},
            tasks={
                "age": {
                    "train": NumericData(values=np.array([2.0, 10.0])),
                    "val": NumericData(values=np.array([float("nan")])),
                },
                # 'q' is only in source 'a' train, so source 'b' val must still flag cross-source leak.
                "pid": {"train": IdentityData(ids=("p1", "p2")), "val": IdentityData(ids=("q",))},
            },
        ),
    }
    return DatasetStatistics(
        overall=overall,
        by_source=by_source,
        skipped_masks=("mask",),
        skipped_tasks=("custom",),
    )


def test_dataset_summary_config_validation() -> None:
    with pytest.raises(ConfigError, match="include_masks"):
        DatasetSummary(include_masks="yes")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="title"):
        DatasetSummary(title="   ")


def test_dataset_summary_singleton_conflict(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    cfg.callbacks["s1"] = ComponentConfig(target="dataset_summary")
    cfg.callbacks["s2"] = ComponentConfig(target="dataset_summary")
    with pytest.raises(ConfigError, match="dataset summary"):
        build_experiment(cfg)


def test_build_dataset_report_shares_bins_and_checks_cross_source_overlap() -> None:
    report = build_dataset_report("demo", _sample_stats())
    age_train = report.overall.tasks["age"]["train"]
    age_val = report.overall.tasks["age"]["val"]
    assert isinstance(age_train, NumericStats) and isinstance(age_val, NumericStats)
    assert age_train.bin_edges == age_val.bin_edges
    assert age_val.missing == 1

    pid_train = report.overall.tasks["pid"]["train"]
    pid_val = report.overall.tasks["pid"]["val"]
    assert isinstance(pid_train, IdentityStats) and isinstance(pid_val, IdentityStats)
    assert pid_train.overlap_with_train is None
    assert pid_val.overlap_with_train == 1
    assert pid_train.bin_edges == pid_val.bin_edges

    # Cross-source leak: 'q' is in overall train (source 'a'), leaked into source 'b' val.
    b_val_pid = report.by_source["b"].tasks["pid"]["val"]
    assert isinstance(b_val_pid, IdentityStats)
    assert b_val_pid.overlap_with_train == 1

    # include_source_tasks=False retains split counts for Rich while skipping per-source task stats.
    compact = build_dataset_report("demo", _sample_stats(), include_source_tasks=False)
    assert compact.by_source["b"].splits == {"train": 2, "val": 1}
    assert compact.by_source["b"].tasks == {}

    console = Console(width=120, no_color=True, force_terminal=False)
    with console.capture() as capture:
        console.print(render_dataset_summary(compact))
    rendered = capture.get()
    assert "Dataset" in rendered
    assert "Source" in rendered
    assert "Total" in rendered
    assert "Share" in rendered
    assert "Sources" not in rendered
    assert "Tasks" not in rendered

    single = build_dataset_report(
        "single",
        DatasetStatistics(overall=_sample_stats().overall, by_source={}, single_source="data"),
    )
    with console.capture() as single_capture:
        console.print(render_dataset_summary(single, single_source="data"))
    single_rendered = single_capture.get()
    assert "Dataset" in single_rendered
    assert "data" in single_rendered
    assert "4 (66.7%)" in single_rendered
    assert "2 (33.3%)" in single_rendered
    assert "100%" in single_rendered
    assert "Sources" not in single_rendered
    assert "Tasks" not in single_rendered


def test_rich_rendering_preserves_bracketed_names_without_blocking_html() -> None:
    stats = DatasetStatistics(
        overall=SliceStatistics(
            splits={"test[/]": 2},
            tasks={"box/h[mm]": {"test[/]": CategoryData(counts={"a": 2}, total=2)}},
        ),
        by_source={"web[train]": SliceStatistics(splits={"test[/]": 2}, tasks={})},
    )
    report = build_dataset_report("brackets", stats)
    console = Console(width=120, no_color=True, force_terminal=False)
    with console.capture() as capture:
        console.print(render_dataset_summary(report))
    rendered = capture.get()
    assert "web[train]" in rendered
    assert "test[/]" in rendered
    assert "box/h[mm]" not in rendered

    cb = DatasetSummary()
    cb.attach(report_name="brackets", collect_stats=lambda: stats, has_html_tracker=True)
    recorder = _HtmlOnlyLogger()
    cb.on_fit_start(SimpleNamespace(is_global_zero=True, loggers=[recorder]), None)  # type: ignore[arg-type]
    assert len(recorder.pages) == 1


def test_on_fit_start_rank_zero_once_console_and_html_upload(caplog: pytest.LogCaptureFixture) -> None:
    cb = DatasetSummary(include_masks=False, title="eda")
    calls = 0

    def _collect() -> DatasetStatistics:
        nonlocal calls
        calls += 1
        return _sample_stats()

    cb.attach(report_name="pets · run1", collect_stats=_collect, has_html_tracker=True)

    recorder = _HtmlOnlyLogger()
    handler = _CaptureHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO):
            cb.on_fit_start(SimpleNamespace(is_global_zero=False, loggers=[recorder]), None)  # type: ignore[arg-type]
            assert calls == 0
            assert recorder.pages == []

            trainer = SimpleNamespace(is_global_zero=True, loggers=[recorder])
            cb.on_fit_start(trainer, None)  # type: ignore[arg-type]
            cb.on_fit_start(trainer, None)  # type: ignore[arg-type]
    finally:
        root.removeHandler(handler)

    assert calls == 1
    assert any(getattr(rec, "renderable", None) is not None for rec in handler.records)
    assert "skipped mask pixel stats" in caplog.text
    assert "skipped unsupported tasks" in caplog.text
    assert "DatasetSummary [pid]: Train overlap: val: 1" in caplog.text
    assert "DatasetSummary [age]: 1 missing" in caplog.text

    assert len(recorder.pages) == 1
    title, series, html_doc, step = recorder.pages[0]
    assert (title, series, step) == ("eda/summary", "summary", 0)
    match = re.search(r'<script id="mlviz-summary-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["title"] == "pets · run1"
    assert [s["name"] for s in payload["sources"]] == ["a", "b"]


def test_on_fit_start_without_html_tracker_and_error_isolation(caplog: pytest.LogCaptureFixture) -> None:
    # Even if a logger object supports log_html, has_html_tracker=False skips HTML rendering/upload.
    recorder = _HtmlOnlyLogger()
    cb_no_html = DatasetSummary()
    cb_no_html.attach(report_name="solo", collect_stats=_sample_stats, has_html_tracker=False)
    cb_no_html.on_fit_start(SimpleNamespace(is_global_zero=True, loggers=[recorder]), None)  # type: ignore[arg-type]
    assert recorder.pages == []

    cb_fail = DatasetSummary()
    cb_fail.attach(report_name="fail", collect_stats=_sample_stats, has_html_tracker=True)
    with caplog.at_level(logging.WARNING):
        cb_fail.on_fit_start(
            SimpleNamespace(is_global_zero=True, loggers=[_HtmlOnlyLogger(fail=True)]),  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
        )
    assert "failed to upload HTML" in caplog.text
