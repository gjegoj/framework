"""Unit tests for dataset table sources and seeded frame capping."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.sources import SOURCE_COLUMN, TableSource, cap_frame, source_registry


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
    assert loaded.drop(columns=[SOURCE_COLUMN]).to_dict(orient="records") == frame.to_dict(orient="records")
    assert loaded[SOURCE_COLUMN].tolist() == ["data", "data"]


def test_table_source_concatenates_path_sequence_and_disambiguates_colliding_stems(tmp_path: Path) -> None:
    p1 = tmp_path / "part1.csv"
    p2 = tmp_path / "part2.csv"
    pd.DataFrame({"id": [1, 2]}).to_csv(p1, index=False)
    pd.DataFrame({"id": [3]}).to_csv(p2, index=False)

    loaded = TableSource([p1, p2]).load()
    assert isinstance(loaded, pd.DataFrame)
    assert loaded["id"].tolist() == [1, 2, 3]
    assert loaded[SOURCE_COLUMN].tolist() == ["part1", "part1", "part2"]

    open_dir = tmp_path / "open"
    local_dir = tmp_path / "local"
    open_dir.mkdir()
    local_dir.mkdir()
    open_csv = open_dir / "train.csv"
    local_csv = local_dir / "train.csv"
    pd.DataFrame({"id": [1]}).to_csv(open_csv, index=False)
    pd.DataFrame({"id": [2]}).to_csv(local_csv, index=False)

    disambiguated = TableSource([open_csv, local_csv]).load()
    assert isinstance(disambiguated, pd.DataFrame)
    assert disambiguated[SOURCE_COLUMN].tolist() == ["open/train", "local/train"]

    same_dir_csv = tmp_path / "one.csv"
    same_dir_tsv = tmp_path / "one.tsv"
    pd.DataFrame({"id": [1]}).to_csv(same_dir_csv, index=False)
    pd.DataFrame({"id": [2]}).to_csv(same_dir_tsv, sep="\t", index=False)
    by_ext = TableSource([same_dir_csv, same_dir_tsv]).load()
    assert isinstance(by_ext, pd.DataFrame)
    assert by_ext[SOURCE_COLUMN].tolist() == ["one.csv", "one.tsv"]


def test_table_source_loads_presplit_mapping_and_named_sources_preserving_existing_column(tmp_path: Path) -> None:
    train_open = tmp_path / "open_train.csv"
    train_local = tmp_path / "local_train.csv"
    val_p = tmp_path / "val.csv"
    pd.DataFrame({"x": [1, 2]}).to_csv(train_open, index=False)
    pd.DataFrame({"x": [3]}).to_csv(train_local, index=False)
    pd.DataFrame({"x": [4], SOURCE_COLUMN: ["custom_val"]}).to_csv(val_p, index=False)

    loaded = TableSource(
        {
            "train": {"open_source": train_open, "local": train_local},
            "val": val_p,
        },
    ).load()
    assert isinstance(loaded, dict)
    assert set(loaded) == {"train", "val"}
    assert loaded["train"]["x"].tolist() == [1, 2, 3]
    assert loaded["train"][SOURCE_COLUMN].tolist() == ["open_source", "open_source", "local"]
    assert loaded["val"][SOURCE_COLUMN].tolist() == ["custom_val"]


def test_table_source_forwards_pandas_kwargs_directly(tmp_path: Path) -> None:
    csv_path = tmp_path / "semicolon.csv"
    csv_path.write_text("id;label\n01;cat\n02;dog\n", encoding="utf-8")

    loaded = TableSource(csv_path, sep=";", dtype={"id": str}, encoding="utf-8").load()
    assert isinstance(loaded, pd.DataFrame)
    assert loaded.to_dict(orient="records") == [
        {"id": "01", "label": "cat", SOURCE_COLUMN: "semicolon"},
        {"id": "02", "label": "dog", SOURCE_COLUMN: "semicolon"},
    ]


def test_table_source_wraps_invalid_reader_kwargs_and_parse_errors(tmp_path: Path) -> None:
    json_path = tmp_path / "data.json"
    json_path.write_text('[{"a": 1}]', encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid read kwargs"):
        TableSource(json_path, sep=";").load()

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(DataError, match="Failed to read table"):
        TableSource(empty_csv).load()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DataError, match="Failed to read table"):
        TableSource(bad_json).load()


@pytest.mark.parametrize(
    ("bad_path", "msg_fragment"),
    [
        ("", "empty"),
        ("   ", "empty"),
        (["   "], "empty"),
        ([], "empty"),
        ({}, "empty"),
        ({"train": []}, "empty"),
        ({"train": {}}, "empty"),
        ({"train": {"": "a.csv"}}, "empty"),
        ({"": "train.csv"}, "empty"),
        (b"train.csv", "expected path"),
        ([123], "expected path"),
    ],
)
def test_table_source_rejects_invalid_path_inputs(bad_path: Any, msg_fragment: str) -> None:
    with pytest.raises(ConfigError, match=msg_fragment):
        TableSource(bad_path)


def test_table_source_distinguishes_missing_or_directory_and_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="does not exist"):
        TableSource(tmp_path / "missing.csv").load()

    with pytest.raises(DataError, match="not a file"):
        TableSource(tmp_path).load()

    for suffix in (".xlsx", ".parquet", ".ndjson"):
        bad_ext = tmp_path / f"data{suffix}"
        bad_ext.write_text("dummy", encoding="utf-8")
        with pytest.raises(ConfigError, match="Unsupported table file extension"):
            TableSource(bad_ext).load()


def test_cap_frame_samples_deterministically_by_count_and_fraction() -> None:
    sorted_frame = pd.DataFrame({"label": ["a"] * 10 + ["b"] * 10})

    capped_a = cap_frame(sorted_frame, 6)
    capped_b = cap_frame(sorted_frame, 6)
    assert len(capped_a) == 6
    assert capped_a["label"].tolist() == capped_b["label"].tolist()
    assert set(capped_a["label"]) == {"a", "b"}

    frac_a = cap_frame(sorted_frame, 0.25)
    frac_b = cap_frame(sorted_frame, 0.25)
    assert len(frac_a) == 5
    assert frac_a["label"].tolist() == frac_b["label"].tolist()

    assert len(cap_frame(sorted_frame, 1.0)) == 20
    assert len(cap_frame(sorted_frame, 0.001)) == 1
    assert len(cap_frame(sorted_frame.iloc[:0], 0.5)) == 0


@pytest.mark.parametrize("bad_cap", [0, -5, 0.0, -0.5, 1.5, float("nan"), float("inf"), True, False])
def test_cap_frame_rejects_invalid_max_samples(bad_cap: Any) -> None:
    frame = pd.DataFrame({"label": ["a", "b"]})
    with pytest.raises(ConfigError, match="max_samples"):
        cap_frame(frame, bad_cap)
