"""Unit tests for dataset table sources and seeded frame capping."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.sources import TableSource, cap_frame, source_registry


def test_table_source_is_registered_in_catalog() -> None:
    assert source_registry.get("table") is TableSource


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".json", ".jsonl"])
def test_table_source_loads_supported_file_formats(tmp_path: Path, suffix: str) -> None:
    frame = pd.DataFrame({"image": ["a.jpg", "b.jpg"], "label": ["cat", "dog"]})
    file_path = tmp_path / f"data{suffix}"

    if suffix == ".csv":
        frame.to_csv(file_path, index=False)
    elif suffix == ".tsv":
        frame.to_csv(file_path, sep="\t", index=False)
    elif suffix == ".json":
        frame.to_json(file_path, orient="records")
    else:
        frame.to_json(file_path, orient="records", lines=True)

    loaded = TableSource(file_path).load()
    assert isinstance(loaded, pd.DataFrame)
    assert loaded.to_dict(orient="records") == frame.to_dict(orient="records")


def test_table_source_concatenates_path_sequence(tmp_path: Path) -> None:
    p1 = tmp_path / "part1.csv"
    p2 = tmp_path / "part2.csv"
    pd.DataFrame({"id": [1, 2]}).to_csv(p1, index=False)
    pd.DataFrame({"id": [3]}).to_csv(p2, index=False)

    loaded = TableSource([p1, p2]).load()
    assert isinstance(loaded, pd.DataFrame)
    assert loaded["id"].tolist() == [1, 2, 3]


def test_table_source_loads_presplit_mapping(tmp_path: Path) -> None:
    train_p = tmp_path / "train.csv"
    val_p = tmp_path / "val.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(train_p, index=False)
    pd.DataFrame({"x": [3]}).to_csv(val_p, index=False)

    loaded = TableSource({"train": train_p, "val": val_p}).load()
    assert isinstance(loaded, dict)
    assert set(loaded) == {"train", "val"}
    assert loaded["train"]["x"].tolist() == [1, 2]
    assert loaded["val"]["x"].tolist() == [3]


def test_table_source_dispatches_parquet_and_forwards_read_kwargs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pq_path = tmp_path / "data.parquet"
    pq_path.write_bytes(b"PAR1")
    recorded: dict[str, Any] = {}

    def _fake_read_parquet(path: Path, **kwargs: Any) -> pd.DataFrame:
        recorded["path"] = path
        recorded["kwargs"] = kwargs
        return pd.DataFrame({"col": [10]})

    monkeypatch.setattr(pd, "read_parquet", _fake_read_parquet)

    loaded = TableSource(pq_path, read_kwargs={"columns": ["col"]}).load()
    assert isinstance(loaded, pd.DataFrame)
    assert loaded["col"].tolist() == [10]
    assert recorded == {"path": pq_path, "kwargs": {"columns": ["col"]}}


def test_table_source_wraps_missing_parquet_engine_into_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pq_path = tmp_path / "data.parquet"
    pq_path.write_bytes(b"PAR1")

    def _raise_import_error(path: Path, **kwargs: Any) -> pd.DataFrame:
        raise ImportError("Unable to find a usable engine")

    monkeypatch.setattr(pd, "read_parquet", _raise_import_error)

    with pytest.raises(ConfigError, match="pyarrow"):
        TableSource(pq_path).load()


@pytest.mark.parametrize(
    ("bad_path", "msg_fragment"),
    [
        ([], "empty"),
        ({}, "empty"),
        ({"train": []}, "empty"),
        ({"": "train.csv"}, "empty"),
    ],
)
def test_table_source_rejects_empty_path_inputs(bad_path: Any, msg_fragment: str) -> None:
    with pytest.raises(ConfigError, match=msg_fragment):
        TableSource(bad_path)


def test_table_source_distinguishes_missing_file_and_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="does not exist"):
        TableSource(tmp_path / "missing.csv").load()

    bad_ext = tmp_path / "data.xlsx"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unsupported table file extension"):
        TableSource(bad_ext).load()


def test_cap_frame_samples_deterministically_across_sorted_classes() -> None:
    sorted_frame = pd.DataFrame({"label": ["a"] * 10 + ["b"] * 10})
    capped_a = cap_frame(sorted_frame, 6)
    capped_b = cap_frame(sorted_frame, 6)

    assert len(capped_a) == 6
    assert capped_a["label"].tolist() == capped_b["label"].tolist()
    assert set(capped_a["label"]) == {"a", "b"}
