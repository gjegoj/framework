"""Unit tests for mlviz.summary."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from mlviz.summary import (
    CategoryStats,
    DatasetReport,
    IdentityStats,
    NumericStats,
    SummarySlice,
    build_summary_payload,
    render_summary_html,
    save_summary_html,
    summarize_slice_tasks,
)


def test_category_stats_validation() -> None:
    stats = CategoryStats(counts={"cat": 5, "dog": 0}, total=5, missing=1, unit="samples")
    assert stats.counts == {"cat": 5, "dog": 0}
    with pytest.raises(ValueError, match="unit"):
        CategoryStats(counts={"cat": 1}, total=1, unit="bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        CategoryStats(counts={"cat": -1}, total=1)
    with pytest.raises(ValueError, match="non-empty"):
        CategoryStats(counts={"": 1}, total=1)


def test_numeric_stats_from_values_handles_normal_constant_empty_and_non_finite() -> None:
    normal = NumericStats.from_values([1.0, 2.0, 3.0, 4.0, float("nan"), float("inf")], num_bins=4)
    assert normal.count == 4
    assert normal.missing == 2
    assert normal.minimum == 1.0
    assert normal.maximum == 4.0
    assert normal.median == pytest.approx(2.5)
    assert normal.mean == pytest.approx(2.5)
    assert normal.std == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
    assert len(normal.hist) == 4
    assert len(normal.bin_edges) == 5
    assert sum(normal.hist) == 4

    const = NumericStats.from_values([5.0, 5.0, 5.0], total_rows=4)
    assert const.count == 3
    assert const.missing == 1
    assert const.std == 0.0
    assert const.bin_edges == (5.0, 5.0)
    assert const.hist == (3,)

    empty = NumericStats.from_values([float("nan")], total_rows=2)
    assert empty.count == 0
    assert empty.missing == 2
    assert empty.mean is None
    assert empty.hist == ()
    assert empty.bin_edges == ()

    with pytest.raises(ValueError, match="total_rows"):
        NumericStats.from_values([1.0, 2.0], total_rows=1)


def test_numeric_stats_from_values_shared_value_range_and_validation() -> None:
    train = NumericStats.from_values([1.0, 5.0, 10.0], num_bins=5, value_range=(0.0, 10.0))
    val = NumericStats.from_values([2.0, 4.0], num_bins=5, value_range=(0.0, 10.0))
    assert train.bin_edges == val.bin_edges == (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
    assert sum(train.hist) == 3
    assert sum(val.hist) == 2

    degenerate = NumericStats.from_values([2.0, 5.0, 8.0], num_bins=5, value_range=(5.0, 5.0))
    assert degenerate.bin_edges == (5.0, 5.0)
    assert degenerate.hist == (1,)

    with pytest.raises(ValueError, match="value_range"):
        NumericStats.from_values([1.0, 2.0], value_range=(5.0, 1.0))
    with pytest.raises(ValueError, match="value_range"):
        NumericStats.from_values([1.0, 2.0], value_range=(float("nan"), 1.0))


def test_identity_stats_from_ids_detects_overlap_and_shares_bins() -> None:
    train = IdentityStats.from_ids(["a", "a", "a", "b", "c"], value_range=(1.0, 3.0))
    assert train.rows == 5
    assert train.unique_ids == 3
    assert train.overlap_with_train is None
    assert (train.per_id_min, train.per_id_median, train.per_id_max) == (1, 1.0, 3)
    assert sum(train.hist) == 3

    val = IdentityStats.from_ids(["b", "d", "d", "e"], train_ids=frozenset(["a", "b", "c"]), value_range=(1.0, 3.0))
    assert val.unique_ids == 3
    assert val.overlap_with_train == 1
    assert val.bin_edges == train.bin_edges

    single = IdentityStats.from_ids(["x", "x"])
    assert single.bin_edges == (2.0, 2.0)
    assert single.hist == (1,)

    empty = IdentityStats.from_ids([], train_ids=["a"])
    assert empty.rows == 0
    assert empty.unique_ids == 0
    assert empty.overlap_with_train == 0
    assert empty.hist == ()


def test_summarize_slice_tasks_reports_train_median_unseen_and_per_split_overlap() -> None:
    item = SummarySlice(
        splits={"val": 2, "train": 2, "test": 1},
        tasks={
            "cls": {
                "val": CategoryStats({"a": 1, "b": 1}, total=2),
                "train": CategoryStats({"a": 2, "b": 0}, total=2),
            },
            "age": {
                "val": NumericStats.from_values([100.0, 100.0]),
                "train": NumericStats.from_values([0.0, 2.0]),
            },
            "pid": {
                "train": IdentityStats.from_ids(["q", "w"]),
                "val": IdentityStats.from_ids(["q"], train_ids=["q", "w"]),
                "test": IdentityStats.from_ids(["q"], train_ids=["q", "w"]),
            },
        },
    )
    overviews = summarize_slice_tasks(item)
    assert overviews["cls"].alerts[0].text == "1 unseen in train"
    assert overviews["cls"].severity == "warn"
    assert "train med 1" in overviews["age"].details
    assert overviews["pid"].severity == "bad"
    assert overviews["pid"].alerts[0].text == "Train overlap: val: 1, test: 1"


def test_build_summary_payload_multisource_and_strict_json() -> None:
    overall = SummarySlice(
        splits={"train": 100, "val": 20, "custom": 10},
        tasks={
            "species": {
                "train": CategoryStats({"cat": 60, "dog": 40}, total=100, unit="samples"),
                "val": CategoryStats({"cat": 12, "dog": 8}, total=20, unit="samples"),
            },
            "age": {
                "train": NumericStats.from_values([1.0, 2.0, 5.0, 9.0], num_bins=4),
                "val": NumericStats.from_values([2.0, 4.0], num_bins=4),
            },
            "anchor/x": {"train": NumericStats.from_values([0.1, 0.5, 0.9], num_bins=3)},
            "anchor/y": {"train": NumericStats.from_values([0.2, 0.6, 0.8], num_bins=3)},
            "pet_id": {
                "train": IdentityStats.from_ids(["p1", "p1", "p2"]),
                "val": IdentityStats.from_ids(["p2", "p3"], train_ids=["p1", "p2"]),
            },
        },
    )
    by_source = {
        "clinic": SummarySlice(
            splits={"train": 60, "val": 20},
            tasks={
                "species": {
                    "train": CategoryStats({"cat": 35, "dog": 25}, total=60, unit="samples"),
                    "val": CategoryStats({"cat": 12, "dog": 8}, total=20, unit="samples"),
                }
            },
        ),
        "web": SummarySlice(
            splits={"train": 40, "custom": 10},
            tasks={
                "species": {
                    "train": CategoryStats({"cat": 25, "dog": 15}, total=40, unit="samples"),
                }
            },
        ),
    }
    report = DatasetReport(name="pets", overall=overall, by_source=by_source)
    payload = build_summary_payload(report)
    json.dumps(payload, allow_nan=False)

    assert payload["split_order"] == ["train", "val", "custom"]
    assert payload["split_colors"]["train"] == "#4f8ff7"
    assert payload["split_colors"]["custom"].startswith("#")
    assert [s["name"] for s in payload["sources"]] == ["clinic", "web"]
    assert payload["sources"][0]["slice"]["splits"] == {"train": 60, "val": 20}
    assert payload["sources"][1]["slice"]["splits"] == {"train": 40, "custom": 10}
    assert "source_matrix" not in payload
    assert "source_colors" not in payload
    assert "by_source" not in payload
    assert "kind" not in payload["overall"]["tasks"]["species"]["train"]
    assert "unit" not in payload["overall"]["tasks"]["species"]["train"]
    assert "overviews" in payload["overall"]

    anchor_x = next(t for t in payload["tasks"] if t["name"] == "anchor/x")
    assert anchor_x["group"] == "anchor"
    assert anchor_x["short_label"] == "x"


def test_dataset_report_rejects_mixed_kinds_and_units_at_construction() -> None:
    with pytest.raises(ValueError, match="mixes stats kinds"):
        DatasetReport(
            name="bad",
            overall=SummarySlice(
                splits={"train": 2},
                tasks={
                    "t": {
                        "train": CategoryStats({"a": 2}, total=2),
                        "val": NumericStats.from_values([1.0, 2.0]),
                    }
                },
            ),
        )

    with pytest.raises(ValueError, match="mixes CategoryStats units"):
        DatasetReport(
            name="bad-unit",
            overall=SummarySlice(
                splits={"train": 2},
                tasks={
                    "t": {
                        "train": CategoryStats({"a": 2}, total=2, unit="samples"),
                        "val": CategoryStats({"a": 100}, total=100, unit="pixels"),
                    }
                },
            ),
        )


def test_render_summary_html_is_self_contained_and_xss_safe(tmp_path: Path) -> None:
    evil = "</script><script>alert(1)</script>"
    report = DatasetReport(
        name=evil,
        overall=SummarySlice(
            splits={"train": 1},
            tasks={"cls": {"train": CategoryStats({evil: 1}, total=1)}},
        ),
    )
    html_doc = render_summary_html(report)
    assert html_doc.startswith("<!doctype html>")
    assert not re.search(r'(src|href)\s*=\s*["\']https?://', html_doc)
    match = re.search(r'<script id="mlviz-summary-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
    assert match is not None
    raw_json = match.group(1)
    assert "</script>" not in raw_json.lower()
    parsed = json.loads(raw_json)
    assert parsed["title"] == evil

    out = tmp_path / "nested" / "summary.html"
    assert save_summary_html(report, out) == out
    assert out.is_file()
