"""Unit tests for pipeline cached_files helper, DDP budget splitting, and progress gating."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from PIL import Image
from rich.console import Console

import mlfw.pipeline.cache as pipeline_cache
from mlfw.config import ExperimentConfig
from mlfw.core import ConfigError, DatasetInfo, Stage
from mlfw.data import PreparedData, TableDataset
from mlfw.data.encoders import ImageEncoder, TextEncoder
from mlfw.pipeline import cached_files


def _make_config(tmp_path: Path, cache: dict[str, Any] | None, *, run_test: bool = True) -> ExperimentConfig:
    data_section: dict[str, Any] = {
        "source": {"_target_": "table", "path": "data.csv"},
        "inputs": {"image": {"_target_": "image", "column": "img"}},
    }
    if cache is not None:
        data_section["cache"] = cache
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "cache-unit", "output_dir": str(tmp_path / "out"), "test": run_test},
            "data": data_section,
            "model": {"_target_": "dummy"},
            "tasks": {
                "cls": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "y", "classes": ["a", "b"]},
                    "loss": {"_target_": "cross_entropy"},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.1}},
        },
    )


def _make_prepared(tmp_path: Path, *, splits: tuple[str, ...], file_based: bool = True) -> PreparedData:
    datasets: dict[str, TableDataset] = {}
    for split in splits:
        img = tmp_path / f"{split}.png"
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img)
        frame = pd.DataFrame({"img": [img.name], "txt": ["hi"]})
        encoder = ImageEncoder("img", root_dir=tmp_path) if file_based else TextEncoder("txt")
        datasets[split] = TableDataset(frame, inputs={"x": encoder}, targets={})
    return PreparedData(
        datasets=datasets,
        info=DatasetInfo(inputs={}, targets={}, split_sizes={s: len(ds) for s, ds in datasets.items()}),
    )


def test_cached_files_disabled_is_noop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, None)
    prepared = _make_prepared(tmp_path, splits=(Stage.TRAIN,))
    with cached_files(cfg, prepared) as stats:
        assert stats is None


def test_cached_files_ddp_budget_divisor_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = _make_prepared(tmp_path, splits=(Stage.TRAIN,))
    cache_dir = tmp_path / "cache"

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    cfg = _make_config(tmp_path, {"mode": "decoded", "max_gib": 4.0, "dir": str(cache_dir)})
    with cached_files(cfg, prepared, num_devices=4) as stats:
        assert stats is not None
        assert stats.capacity_bytes == 1024**3

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    with cached_files(cfg, prepared, num_devices=1) as stats:
        assert stats is not None
        assert stats.capacity_bytes == 1024**3

    with cached_files(cfg, prepared, num_devices=2) as stats:
        assert stats is not None
        assert stats.capacity_bytes == 1024**3

    for bad in ("0", "abc"):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", bad)
        with pytest.raises(ConfigError, match="LOCAL_WORLD_SIZE"), cached_files(cfg, prepared, num_devices=1):
            pass

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    tiny_cfg = _make_config(tmp_path, {"mode": "decoded", "max_gib": 1e-12, "dir": str(cache_dir)})
    with pytest.raises(ConfigError, match="0 bytes"), cached_files(tiny_cfg, prepared, num_devices=2):
        pass


def test_cached_files_split_filtering_and_empty_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "unused_cache"

    # Missing val in default [train, val] is silently skipped; train still cached.
    train_only = _make_prepared(tmp_path, splits=(Stage.TRAIN,))
    default_cfg = _make_config(tmp_path, {"mode": "decoded", "dir": str(cache_dir)})
    assert default_cfg.data.cache is not None
    assert default_cfg.data.cache.splits == (Stage.TRAIN, Stage.VAL)
    with cached_files(default_cfg, train_only) as stats:
        assert stats is not None
        assert stats.files == 1
    assert list(cache_dir.iterdir()) == []

    # Inactive test split skips before validating LOCAL_WORLD_SIZE or max_gib.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "abc")
    test_only = _make_prepared(tmp_path, splits=(Stage.TEST,))
    test_cfg_off = _make_config(
        tmp_path,
        {"mode": "decoded", "splits": ["test"], "max_gib": 1e-12, "dir": str(tmp_path / "no_dir")},
        run_test=False,
    )
    with cached_files(test_cfg_off, test_only) as stats:
        assert stats is None
    assert not (tmp_path / "no_dir").exists()
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)

    test_cfg_on = _make_config(tmp_path, {"mode": "decoded", "splits": ["test"], "dir": str(cache_dir)}, run_test=True)
    with cached_files(test_cfg_on, test_only) as stats:
        assert stats is not None
        assert stats.files == 1
    assert list(cache_dir.iterdir()) == []

    # Non-file dataset yields None without creating directory.
    text_only = _make_prepared(tmp_path, splits=(Stage.TRAIN,), file_based=False)
    text_dir = tmp_path / "text_no_dir"
    text_cfg = _make_config(tmp_path, {"mode": "decoded", "dir": str(text_dir)})
    with cached_files(text_cfg, text_only) as stats:
        assert stats is None
    assert not text_dir.exists()


def test_cached_files_calls_file_fields_once_and_skips_progress_when_noninteractive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _make_prepared(tmp_path, splits=(Stage.TRAIN,))
    ds = prepared.datasets[Stage.TRAIN]
    field_calls = 0
    orig_file_fields = ds.file_fields

    def _spy_fields() -> Any:
        nonlocal field_calls
        field_calls += 1
        return orig_file_fields()

    monkeypatch.setattr(ds, "file_fields", _spy_fields)
    monkeypatch.setattr(pipeline_cache, "get_console", lambda: Console(force_terminal=False))
    monkeypatch.setattr(pipeline_cache, "global_rank", lambda: 0)

    seen_callbacks: list[object] = []
    orig_ctx = pipeline_cache.cached_dataset_files

    def _spy_ctx(*args: Any, **kwargs: Any) -> Any:
        seen_callbacks.append(kwargs.get("on_progress"))
        return orig_ctx(*args, **kwargs)

    monkeypatch.setattr(pipeline_cache, "cached_dataset_files", _spy_ctx)

    cfg = _make_config(tmp_path, {"mode": "decoded", "dir": str(tmp_path / "cache")})
    with cached_files(cfg, prepared) as stats:
        assert stats is not None
        assert stats.files == 1
    assert field_calls == 1
    assert seen_callbacks == [None]

    # Rank != 0 also disables progress callback even in a terminal.
    seen_callbacks.clear()
    monkeypatch.setattr(pipeline_cache, "get_console", lambda: Console(force_terminal=True))
    monkeypatch.setattr(pipeline_cache, "global_rank", lambda: 1)
    with cached_files(cfg, prepared) as stats:
        assert stats is not None
    assert seen_callbacks == [None]
