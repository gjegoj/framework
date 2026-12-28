"""Unit tests for mlfw.data.statistics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mlfw.core import DataError, DatasetInfo, InputInfo, Modality, TargetEncoder, TargetInfo
from mlfw.data import (
    SOURCE_COLUMN,
    CategoryData,
    ColumnSplit,
    ContinuousEncoder,
    IdentityData,
    IdentityEncoder,
    LabelEncoder,
    MaskEncoder,
    MultilabelEncoder,
    NumericData,
    PreparedData,
    RawEncoder,
    TableDataset,
    TableSource,
    collect_dataset_statistics,
    prepare_table_data,
)


class _DummyCustomEncoder(TargetEncoder):
    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def has_column(self) -> bool:
        return True

    def describe(self) -> TargetInfo:
        return TargetInfo(name=self.name)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        del train_frame
        return self.describe()

    def validate(self, frame: pd.DataFrame) -> None:
        del frame

    def load(self, row: Mapping[str, Any]) -> Any:
        return row

    def encode(self, value: Any) -> Any:
        return value


def _make_prepared(
    frames: dict[str, pd.DataFrame],
    targets: Mapping[str, TargetEncoder],
) -> PreparedData:
    datasets = {
        split: TableDataset(
            frame,
            inputs={"raw": RawEncoder("x")},
            targets=targets,
        )
        for split, frame in frames.items()
    }
    info = DatasetInfo(
        inputs={"raw": InputInfo("raw", Modality.TABULAR)},
        targets={name: enc.describe() for name, enc in targets.items()},
        split_sizes={split: len(frame) for split, frame in frames.items()},
    )
    return PreparedData(datasets=datasets, info=info)


def test_collect_statistics_via_prepare_table_data_and_dedups_multilabel(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "split": ["train", "train", "train", "val"],
            SOURCE_COLUMN: ["s1", "s1", "s2", "s1"],
            "x": [1.0, 2.0, 3.0, 4.0],
            "species": ["cat", "dog", None, "cat"],
            "tags": ["a,a,b", "b", "", "a"],
            "flag_p": [1, 0, 1, 0],
            "flag_q": [0, 1, 1, 1],
            "age": [2.0, 4.0, 6.0, 5.0],
            "ax": [0.1, 0.5, 0.9, 0.3],
            "ay": [0.2, 0.4, 0.8, 0.6],
            "pid": ["id1", "id2", "id1", "id2"],
        }
    ).to_csv(csv_path, index=False)

    prepared = prepare_table_data(
        TableSource(csv_path, keep_default_na=False, na_values={"species": [""]}),
        inputs={"raw": RawEncoder("x")},
        targets={
            "species": LabelEncoder("species", "species", classes=["cat", "dog", "bird"], ignore_index=-100),
            "tags": MultilabelEncoder("tags", "tags", classes=["a", "b"]),
            "flags": MultilabelEncoder("flags", ["flag_p", "flag_q"]),
            "age": ContinuousEncoder("age", "age"),
            "anchor": ContinuousEncoder("anchor", ["ax", "ay"]),
            "pid": IdentityEncoder("pid", "pid"),
            "custom": _DummyCustomEncoder("custom"),
        },
        split=ColumnSplit("split"),
    )

    # Exposed columns must be immutable tuples, not live lists.
    assert isinstance(prepared.datasets["train"].columns["species"], tuple)
    with pytest.raises(TypeError):
        prepared.datasets["train"].columns["species"][0] = "dog"  # type: ignore[index]

    stats = collect_dataset_statistics(prepared)
    assert stats.skipped_tasks == ("custom",)
    assert stats.overall.splits == {"train": 3, "val": 1}
    assert set(stats.by_source) == {"s1", "s2"}
    assert stats.by_source["s1"].splits == {"train": 2, "val": 1}
    assert stats.by_source["s2"].splits == {"train": 1}

    species_tr = stats.overall.tasks["species"]["train"]
    assert isinstance(species_tr, CategoryData)
    assert species_tr.counts == {"cat": 1, "dog": 1, "bird": 0}
    assert (species_tr.total, species_tr.missing, species_tr.unit) == (2, 1, "samples")

    # Duplicate label "a,a,b" in row 0 must count once per row.
    tags_tr = stats.overall.tasks["tags"]["train"]
    assert isinstance(tags_tr, CategoryData)
    assert (tags_tr.counts, tags_tr.total, tags_tr.unit) == ({"a": 1, "b": 2}, 3, "labels")
    tags_s1_tr = stats.by_source["s1"].tasks["tags"]["train"]
    assert isinstance(tags_s1_tr, CategoryData)
    assert (tags_s1_tr.counts, tags_s1_tr.total) == ({"a": 1, "b": 2}, 2)

    flags_tr = stats.overall.tasks["flags"]["train"]
    assert isinstance(flags_tr, CategoryData)
    assert (flags_tr.counts, flags_tr.unit) == ({"flag_p": 2, "flag_q": 2}, "labels")

    age_tr = stats.overall.tasks["age"]["train"]
    assert isinstance(age_tr, NumericData)
    assert np.allclose(age_tr.values, [2.0, 4.0, 6.0])

    assert {"anchor/ax", "anchor/ay"} <= set(stats.overall.tasks)
    assert "anchor" not in stats.overall.tasks

    pid_tr = stats.overall.tasks["pid"]["train"]
    assert isinstance(pid_tr, IdentityData)
    assert pid_tr.ids == ("id1", "id2", "id1")


def test_collect_statistics_mask_ignore_inside_range_and_unknown_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    Image.fromarray(np.array([[0, 0], [1, 1]], dtype=np.uint8)).save(tmp_path / "m_ign.png")
    Image.fromarray(np.array([[0, 1], [255, 255]], dtype=np.uint8)).save(tmp_path / "m_unk.png")

    # ignore_index=0 overlaps class index 0: ignored pixels must not be double-counted into counts.
    train_ign = pd.DataFrame({"x": [1.0, 2.0], SOURCE_COLUMN: ["s1", "s2"], "mask": ["m_ign.png", "m_ign.png"]})
    mask_ign = MaskEncoder("mask", "mask", classes=["bg", "pet"], root_dir=tmp_path, ignore_index=0)
    prep_ign = _make_prepared({"train": train_ign}, {"mask": mask_ign})

    load_calls = 0
    orig_load = mask_ign.load

    def _counting_load(row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        nonlocal load_calls
        load_calls += 1
        return orig_load(row)

    monkeypatch.setattr(mask_ign, "load", _counting_load)

    assert collect_dataset_statistics(prep_ign, include_masks=False).skipped_masks == ("mask",)
    assert load_calls == 0

    stats_ign = collect_dataset_statistics(prep_ign, include_masks=True)
    assert load_calls == 2
    m_tr = stats_ign.overall.tasks["mask"]["train"]
    assert isinstance(m_tr, CategoryData)
    assert (m_tr.counts, m_tr.total, m_tr.missing) == ({"bg": 0, "pet": 4}, 4, 4)

    # Without ignore_index, out-of-range pixel 255 must warn without dropping silently.
    train_unk = pd.DataFrame({"x": [1.0], "mask": ["m_unk.png"]})
    mask_unk = MaskEncoder("mask", "mask", classes=["bg", "pet"], root_dir=tmp_path)
    with caplog.at_level("WARNING"):
        stats_unk = collect_dataset_statistics(
            _make_prepared({"train": train_unk}, {"mask": mask_unk}), include_masks=True
        )
    m_unk = stats_unk.overall.tasks["mask"]["train"]
    assert isinstance(m_unk, CategoryData)
    assert (m_unk.counts, m_unk.total, m_unk.missing) == ({"bg": 1, "pet": 1}, 2, 0)
    assert "2 pixel(s) outside 0..1" in caplog.text


def test_collect_statistics_detects_task_key_collision_and_omits_single_source() -> None:
    frame = pd.DataFrame(
        {"x": [1.0, 2.0], SOURCE_COLUMN: ["only", "only"], "ax": [0.1, 0.2], "ay": [0.3, 0.4], "lbl": ["a", "b"]}
    )
    single = collect_dataset_statistics(
        _make_prepared({"train": frame}, {"cls": LabelEncoder("cls", "lbl", classes=["a", "b"])})
    )
    assert single.by_source == {}

    colliding = _make_prepared(
        {"train": frame},
        {
            "anchor": ContinuousEncoder("anchor", ["ax", "ay"]),
            "anchor/ax": LabelEncoder("anchor/ax", "lbl", classes=["a", "b"]),
        },
    )
    with pytest.raises(DataError, match="key collision on 'anchor/ax'"):
        collect_dataset_statistics(colliding)
