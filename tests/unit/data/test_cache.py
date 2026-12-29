"""Unit tests for Stage 1 decoded mmap file cache and encoder reader boundary."""

from __future__ import annotations

import copy
import errno
import gc
import sys
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from torch.utils.data import DataLoader

import mlfw.data.cache as cache_mod
from mlfw.core import CategoryData, ConfigError, DataError, DatasetInfo, Geometry, InputEncoder, InputInfo, Modality
from mlfw.data.cache import CacheMode, _StoredRecord, cached_dataset_files
from mlfw.data.dataset import TableDataset, collate_batch
from mlfw.data.encoders import ImageEncoder, MaskEncoder, MaskInputEncoder
from mlfw.data.prepare import PreparedData
from mlfw.data.statistics import collect_dataset_statistics


def _write_rgb_png(path: Path, value: tuple[int, int, int], size: tuple[int, int] = (12, 8)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=value).save(path)
    return path


def _write_gray_png(path: Path, value: int, size: tuple[int, int] = (12, 8)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=value).save(path)
    return path


def _write_uint16_mask(path: Path, arr: np.ndarray[Any, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr.astype(np.uint16))
    return path


def _make_pair_dataset(
    tmp_path: Path,
    count: int = 4,
    *,
    size: tuple[int, int] = (12, 8),
    prefix: str = "s",
) -> tuple[TableDataset, list[Path], list[Path], ImageEncoder, MaskEncoder]:
    img_paths: list[Path] = []
    mask_paths: list[Path] = []
    for idx in range(count):
        img_paths.append(
            _write_rgb_png(tmp_path / f"{prefix}_img_{idx}.png", (idx * 20 % 256, idx * 7 % 256, 40), size),
        )
        mask_paths.append(_write_gray_png(tmp_path / f"{prefix}_mask_{idx}.png", idx % 2, size))
    frame = pd.DataFrame(
        {
            "img": [p.name for p in img_paths],
            "mask": [p.name for p in mask_paths],
        },
    )
    img_enc = ImageEncoder("img", root_dir=tmp_path)
    mask_enc = MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=tmp_path)
    ds = TableDataset(frame, inputs={"image": img_enc}, targets={"seg": mask_enc})
    return ds, img_paths, mask_paths, img_enc, mask_enc


def _img_dataset(tmp_path: Path, names: list[str]) -> TableDataset:
    return TableDataset(
        pd.DataFrame({"img": names}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )


def _measure_cache_file_size(ds: TableDataset, cache_dir: Path, *, mode: CacheMode = "decoded") -> int:
    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode=mode,
        max_bytes=16 * 1024 * 1024,
        workers=1,
        cache_dir=cache_dir,
    ) as stats:
        assert stats.path is not None
        return stats.path.stat().st_size


class _CustomColumnEncoder(InputEncoder):
    """Third-party-like encoder exposing ``.column`` that caching must never touch."""

    def __init__(self, column: str) -> None:
        self.column = column
        self.calls = 0

    @property
    def geometry(self) -> Geometry:
        return Geometry.NONE

    def describe(self, name: str) -> InputInfo:
        return InputInfo(name=name, modality=Modality.TABULAR)

    def validate(self, frame: pd.DataFrame) -> None:
        del frame

    def load(self, row: Mapping[str, Any]) -> Any:
        self.calls += 1
        return row[self.column]

    def encode(self, value: Any) -> Any:
        return value


class _CustomImageSubclass(ImageEncoder):
    """User subclass of ``ImageEncoder`` that caching must skip because its format may differ."""

    def __init__(self, column: str, root_dir: Path) -> None:
        super().__init__(column, root_dir=root_dir)
        self.direct_calls = 0

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        self.direct_calls += 1
        return super().load(row)


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["decoded", "bytes"])
def test_cache_hits_parent_and_spawn_workers_after_source_deletion(tmp_path: Path, mode: CacheMode) -> None:
    img_paths: list[Path] = []
    mask_paths: list[Path] = []
    for idx in range(6):
        if mode == "bytes":
            img_path = tmp_path / f"img_{idx}.jpg"
            Image.new("RGB", (12, 8), color=(idx * 30 % 256, 20, 60)).save(img_path, format="JPEG", quality=90)
            img_paths.append(img_path)
        else:
            img_paths.append(_write_rgb_png(tmp_path / f"img_{idx}.png", (idx * 20 % 256, idx * 7 % 256, 40), (12, 8)))
        mask_paths.append(_write_gray_png(tmp_path / f"mask_{idx}.png", idx % 2, (12, 8)))
    img_enc = ImageEncoder("img", root_dir=tmp_path)
    mask_enc = MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=tmp_path)
    ds = TableDataset(
        pd.DataFrame({"img": [p.name for p in img_paths], "mask": [p.name for p in mask_paths]}),
        inputs={"image": img_enc},
        targets={"seg": mask_enc},
    )
    expected = [ds[i] for i in range(len(ds))]

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode=mode,
        max_bytes=16 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
    ) as stats:
        assert stats.files == 12
        assert stats.path is not None and stats.path.exists()
        assert not stats.budget_reached
        assert img_enc._file_reader is None
        assert mask_enc._file_reader is None

        # Prove real cache hits by removing every source file after warming.
        for path in (*img_paths, *mask_paths):
            path.unlink()

        for idx, exp in enumerate(expected):
            got = ds[idx]
            assert np.array_equal(got.inputs["image"], exp.inputs["image"])
            assert np.array_equal(got.targets["seg"].numpy(), exp.targets["seg"].numpy())

        loader = DataLoader(
            ds,
            batch_size=2,
            num_workers=2,
            shuffle=False,
            persistent_workers=True,
            multiprocessing_context="spawn",
            collate_fn=collate_batch,
        )
        for _epoch in range(2):
            batches = list(loader)
            assert len(batches) == 3
            rebuilt_imgs = np.concatenate([b.inputs["image"].numpy() for b in batches], axis=0)
            rebuilt_masks = np.concatenate([b.targets["seg"].numpy() for b in batches], axis=0)
            assert np.array_equal(rebuilt_imgs, np.stack([e.inputs["image"] for e in expected], axis=0))
            assert np.array_equal(rebuilt_masks, np.stack([e.targets["seg"].numpy() for e in expected], axis=0))
            assert stats.path.exists()
        del loader
        cached_path = stats.path

    assert not cached_path.exists()
    assert img_enc._file_reader is None
    assert mask_enc._file_reader is None


@pytest.mark.skipif(sys.platform != "linux", reason="fork multiprocessing check targets Linux")
def test_decoded_cache_hits_fork_workers_on_linux(tmp_path: Path) -> None:
    ds, img_paths, mask_paths, _img_enc, _mask_enc = _make_pair_dataset(tmp_path, count=4)
    expected = [ds[i] for i in range(len(ds))]

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=8 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
    ) as stats:
        for path in (*img_paths, *mask_paths):
            path.unlink()
        assert np.array_equal(ds[0].inputs["image"], expected[0].inputs["image"])

        loader = DataLoader(
            ds,
            batch_size=2,
            num_workers=2,
            shuffle=False,
            multiprocessing_context="fork",
            collate_fn=collate_batch,
        )
        batches = list(loader)
        assert stats.path is not None and stats.path.exists()
        rebuilt = np.concatenate([b.inputs["image"].numpy() for b in batches], axis=0)
        assert np.array_equal(rebuilt, np.stack([e.inputs["image"] for e in expected], axis=0))
        cached_path = stats.path

    assert not cached_path.exists()


def test_spawn_pickle_overhead_is_constant_as_file_count_grows(tmp_path: Path) -> None:
    deltas: list[int] = []
    for count in (20, 200):
        img_paths = [
            _write_rgb_png(tmp_path / f"n{count}" / f"i_{i:04d}.png", (i % 256, 10, 20), (4, 4)) for i in range(count)
        ]
        frame = pd.DataFrame({"img": [p.name for p in img_paths]})
        ds = TableDataset(frame, inputs={"image": ImageEncoder("img", root_dir=tmp_path / f"n{count}")}, targets={})
        base_size = len(ForkingPickler.dumps(ds))
        with cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=16 * 1024 * 1024,
            workers=4,
            cache_dir=tmp_path / f"cache_{count}",
        ) as stats:
            assert stats.files == count
            cached_size = len(ForkingPickler.dumps(ds))
        deltas.append(cached_size - base_size)

    assert deltas[0] < 1024
    assert abs(deltas[1] - deltas[0]) < 64


def test_warming_releases_stored_records_before_yielding(tmp_path: Path) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=4)
    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=8 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
    ) as stats:
        assert stats.files == 8
        gc.collect()
        live_records = [obj for obj in gc.get_objects() if type(obj) is _StoredRecord]
        assert live_records == []


def test_partial_budget_serves_hits_from_cache_and_misses_from_disk(tmp_path: Path) -> None:
    img_paths = [_write_rgb_png(tmp_path / f"img_{i}.png", (i * 40, 20, 10), (16, 16)) for i in range(4)]
    enc = ImageEncoder("img", root_dir=tmp_path)
    two_ds = TableDataset(pd.DataFrame({"img": [p.name for p in img_paths[:2]]}), inputs={"image": enc}, targets={})
    two_entry_size = _measure_cache_file_size(two_ds, tmp_path / "measure")

    ds = TableDataset(pd.DataFrame({"img": [p.name for p in img_paths]}), inputs={"image": enc}, targets={})
    expected = [ds[i].inputs["image"] for i in range(4)]

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=two_entry_size,
        workers=1,
        cache_dir=tmp_path / "cache",
    ) as stats:
        assert stats.files == 2
        assert stats.budget_reached
        assert "stopped at budget" in stats.summary()

        # Delete cached files (0, 1); keep miss (2); delete miss (3).
        img_paths[0].unlink()
        img_paths[1].unlink()
        img_paths[3].unlink()

        assert np.array_equal(ds[0].inputs["image"], expected[0])
        assert np.array_equal(ds[1].inputs["image"], expected[1])
        assert np.array_equal(ds[2].inputs["image"], expected[2])
        with pytest.raises(DataError, match="does not exist"):
            _ = ds[3]


def test_encoder_semantics_isolation_and_statistics(tmp_path: Path) -> None:
    shared_img = _write_rgb_png(tmp_path / "root_a" / "same.png", (10, 80, 200), (10, 6))
    _write_rgb_png(tmp_path / "root_b" / "same.png", (200, 30, 10), (10, 6))
    mask_arr = np.full((6, 10), 1, dtype=np.uint16)
    mask_arr[0, :3] = 0
    mask_arr[1, :5] = 65535
    aux_path = _write_uint16_mask(tmp_path / "root_a" / "aux_mask.png", mask_arr)
    tgt_path = _write_uint16_mask(tmp_path / "root_a" / "tgt_mask.png", mask_arr)

    frame = pd.DataFrame(
        {
            "img": ["same.png"],
            "aux_mask": ["aux_mask.png"],
            "tgt_mask": ["tgt_mask.png"],
            "custom": ["hello"],
        },
    )
    rgb_enc = ImageEncoder("img", root_dir=tmp_path / "root_a", color_mode="RGB")
    gray_enc = ImageEncoder("img", root_dir=tmp_path / "root_a", color_mode="GRAY")
    other_root_enc = ImageEncoder("img", root_dir=tmp_path / "root_b", color_mode="RGB")
    aux_enc = MaskInputEncoder("aux_mask", root_dir=tmp_path / "root_a")
    tgt_enc = MaskEncoder("seg", "tgt_mask", classes=["bg", "fg"], root_dir=tmp_path / "root_a", ignore_index=65535)
    custom_enc = _CustomColumnEncoder("custom")

    ds = TableDataset(
        frame,
        inputs={"rgb": rgb_enc, "gray": gray_enc, "other": other_root_enc, "custom": custom_enc},
        targets={"seg": tgt_enc},
        aux={"roi": aux_enc},
    )
    assert len(ds.file_fields()) == 5
    expected = ds[0]
    expected_source = ds.resolve_source("rgb", 0)

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=8 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
    ) as stats:
        assert stats.files == 5
        shared_img.unlink()
        (tmp_path / "root_b" / "same.png").unlink()
        aux_path.unlink()
        tgt_path.unlink()

        got = ds[0]
        assert got.inputs["rgb"].shape == (6, 10, 3)
        assert got.inputs["gray"].shape == (6, 10)
        assert got.inputs["other"].tolist() == expected.inputs["other"].tolist()
        assert got.inputs["rgb"][0, 0].tolist() == [10, 80, 200]
        assert got.inputs["other"][0, 0].tolist() == [200, 30, 10]
        assert got.targets["seg"].dtype.is_floating_point is False
        assert int((got.targets["seg"] == 65535).sum().item()) == 5
        assert np.array_equal(got.targets["seg"].numpy(), expected.targets["seg"].numpy())
        assert got.inputs["custom"] == "hello"
        assert ds.resolve_source("rgb", 0) == expected_source

        got.inputs["rgb"][:] = 0
        assert ds[0].inputs["rgb"][0, 0].tolist() == [10, 80, 200]

        prepared = PreparedData(
            datasets={"train": ds},
            info=DatasetInfo(inputs={}, targets={}, split_sizes={"train": len(ds)}),
        )
        summary_stats = collect_dataset_statistics(prepared, include_masks=True)
        seg_data = summary_stats.overall.tasks["seg"]["train"]
        assert isinstance(seg_data, CategoryData)
        assert seg_data.missing == 5
        assert not summary_stats.skipped_masks

    assert all(enc._file_reader is None for enc in (rgb_enc, gray_enc, other_root_enc, aux_enc, tgt_enc))


def test_subclass_and_columnless_encoders_are_not_cached(tmp_path: Path) -> None:
    _write_rgb_png(tmp_path / "img.png", (5, 10, 15), (6, 4))
    frame = pd.DataFrame({"img": ["img.png"]})
    none_col_enc = MaskEncoder("ghost", None, classes=["bg", "fg"])
    ghost_ds = TableDataset(frame, inputs={}, targets={"ghost": none_col_enc})
    assert ghost_ds.file_fields() == ()

    subclass_enc = _CustomImageSubclass("img", root_dir=tmp_path)
    ds = TableDataset(frame, inputs={"sub": subclass_enc}, targets={})
    assert ds.file_fields() == ()
    with cached_dataset_files({"train": ds}, splits=("train",), mode="decoded", max_bytes=1024 * 1024) as stats:
        assert stats.files == 0
        assert ds[0].inputs["sub"][0, 0].tolist() == [5, 10, 15]
    assert subclass_enc.direct_calls == 1
    assert subclass_enc._file_reader is None


def test_warming_is_deterministic_under_first_file_delay_and_stops_early(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached_results: dict[int, np.ndarray[Any, Any]] = {}
    orig_load = ImageEncoder.load

    def _delayed_load(self: ImageEncoder, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        if row[self.column] == "f_0.png":
            time.sleep(0.08)
        return orig_load(self, row)

    for num_workers in (1, 4):
        run_dir = tmp_path / f"run_{num_workers}"
        paths = [_write_rgb_png(run_dir / f"f_{i}.png", (i * 30, 0, 0), (16, 16)) for i in range(12)]
        enc = ImageEncoder("img", root_dir=run_dir)
        first_ds = TableDataset(pd.DataFrame({"img": [paths[0].name]}), inputs={"image": enc}, targets={})
        one_entry_limit = _measure_cache_file_size(first_ds, run_dir / "measure")

        names = [p.name for p in paths]
        if num_workers == 4:
            names.append("never_opened.png")
        ds = TableDataset(pd.DataFrame({"img": names}), inputs={"image": enc}, targets={})

        monkeypatch.setattr(ImageEncoder, "load", _delayed_load)
        with cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=one_entry_limit,
            workers=num_workers,
            cache_dir=run_dir / "cache",
        ) as stats:
            assert stats.files == 1
            assert stats.budget_reached
            monkeypatch.setattr(ImageEncoder, "load", orig_load)
            paths[0].unlink()
            paths[1].unlink()
            cached_results[num_workers] = ds[0].inputs["image"]
            with pytest.raises(DataError, match="does not exist"):
                _ = ds[1]

    assert np.array_equal(cached_results[1], cached_results[4])


@pytest.mark.parametrize("workers", [1, 4])
def test_exact_budget_cutoff_ignores_missing_second_file(tmp_path: Path, workers: int) -> None:
    first = _write_rgb_png(tmp_path / "first.png", (7, 8, 9), (16, 16))
    enc = ImageEncoder("img", root_dir=tmp_path)
    first_ds = TableDataset(pd.DataFrame({"img": [first.name]}), inputs={"image": enc}, targets={})
    exact_one = _measure_cache_file_size(first_ds, tmp_path / "measure")

    ds = TableDataset(
        pd.DataFrame({"img": [first.name, "missing_second.png"]}),
        inputs={"image": enc},
        targets={},
    )
    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=exact_one,
        workers=workers,
        cache_dir=tmp_path / f"cache_{workers}",
    ) as stats:
        assert stats.files == 1
        assert stats.budget_reached
        first.unlink()
        assert ds[0].inputs["image"][0, 0].tolist() == [7, 8, 9]


@pytest.mark.parametrize("mode", ["decoded", "bytes"])
def test_exact_budget_boundary_includes_index_and_key_width_growth(tmp_path: Path, mode: CacheMode) -> None:
    short_path = _write_rgb_png(tmp_path / "a.png", (1, 2, 3), (8, 8))
    long_path = _write_rgb_png(tmp_path / ("b" * 80 + ".png"), (4, 5, 6), (8, 8))
    ds = _img_dataset(tmp_path, [short_path.name, long_path.name])
    exact_two = _measure_cache_file_size(ds, tmp_path / "measure", mode=mode)

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode=mode,
        max_bytes=exact_two,
        workers=1,
        cache_dir=tmp_path / "exact",
    ) as stats:
        assert stats.files == 2
        assert stats.used_bytes == exact_two
        assert not stats.budget_reached

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode=mode,
        max_bytes=exact_two - 1,
        workers=1,
        cache_dir=tmp_path / "minus1",
    ) as stats:
        assert stats.files == 1
        assert stats.budget_reached


def test_zero_fit_and_empty_splits_leave_no_temp_files(tmp_path: Path) -> None:
    ds, _img_paths, _mask_paths, _img_enc, _mask_enc = _make_pair_dataset(tmp_path, count=2)
    cache_dir = tmp_path / "cache"

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=16,
        workers=1,
        cache_dir=cache_dir,
    ) as stats:
        assert stats.files == 0
        assert stats.budget_reached
        assert stats.path is None
        assert "first file exceeds budget" in stats.summary()
        assert list(cache_dir.iterdir()) == []
        assert ds[0].inputs["image"].shape == (8, 12, 3)

    with cached_dataset_files(
        {"train": ds},
        splits=("val",),
        mode="decoded",
        max_bytes=1024 * 1024,
        workers=1,
        cache_dir=tmp_path / "unused_dir",
    ) as stats:
        assert stats.files == 0
        assert not stats.budget_reached
        assert stats.path is None
        assert not (tmp_path / "unused_dir").exists()


def test_decoded_warming_fails_fast_on_corrupt_png_and_rgb_mask(tmp_path: Path) -> None:
    bad_img = tmp_path / "bad.png"
    bad_img.write_bytes(b"corrupt")
    ds_img = TableDataset(
        pd.DataFrame({"img": ["bad.png"]}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )
    cache_dir = tmp_path / "cache_img"

    with (
        pytest.raises(DataError, match="Could not decode"),
        cached_dataset_files(
            {"train": ds_img},
            splits=("train",),
            mode="decoded",
            max_bytes=1024 * 1024,
            cache_dir=cache_dir,
        ),
    ):
        pass
    assert list(cache_dir.iterdir()) == []

    rgb_mask = _write_rgb_png(tmp_path / "rgb_mask.png", (1, 1, 1))
    ds_mask = TableDataset(
        pd.DataFrame({"mask": [rgb_mask.name]}),
        inputs={},
        targets={"seg": MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=tmp_path)},
    )
    cache_dir_mask = tmp_path / "cache_mask"
    with (
        pytest.raises(DataError, match="single-channel integer image"),
        cached_dataset_files(
            {"train": ds_mask},
            splits=("train",),
            mode="decoded",
            max_bytes=1024 * 1024,
            cache_dir=cache_dir_mask,
        ),
    ):
        pass
    assert list(cache_dir_mask.iterdir()) == []


def test_cleanup_on_body_error_removes_file_and_restores_encoders(tmp_path: Path) -> None:
    train_ds, _, _, train_img_enc, _ = _make_pair_dataset(tmp_path / "t", count=2, prefix="tr")
    val_ds, _, _, val_img_enc, _ = _make_pair_dataset(tmp_path / "v", count=2, prefix="va")
    cache_dir = tmp_path / "cache"
    seen_path: list[Path] = []

    with (
        pytest.raises(RuntimeError, match="boom"),
        cached_dataset_files(
            {"train": train_ds, "val": val_ds},
            splits=("train", "val"),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=cache_dir,
        ) as stats,
    ):
        assert stats.path is not None
        seen_path.append(stats.path)
        raise RuntimeError("boom")

    assert seen_path and not seen_path[0].exists()
    assert train_img_enc._file_reader is None
    assert val_img_enc._file_reader is None


def test_body_oserror_propagates_unchanged_for_empty_and_non_empty_cache(tmp_path: Path) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=2)
    cache_dir = tmp_path / "cache"

    for max_bytes, expected_files in ((16, 0), (8 * 1024 * 1024, 4)):
        with (
            pytest.raises(OSError, match="checkpoint write failed") as exc_info,
            cached_dataset_files(
                {"train": ds},
                splits=("train",),
                mode="decoded",
                max_bytes=max_bytes,
                cache_dir=cache_dir,
            ) as stats,
        ):
            assert stats.files == expected_files
            raise OSError("checkpoint write failed")
        assert type(exc_info.value) is OSError
        assert list(cache_dir.iterdir()) == []


def test_cleanup_on_second_split_attach_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train_ds, _, _, train_img_enc, _ = _make_pair_dataset(tmp_path / "t", count=2, prefix="tr")
    val_ds, _, _, _, _ = _make_pair_dataset(tmp_path / "v", count=2, prefix="va")
    cache_dir = tmp_path / "cache"
    orig_use = TableDataset.use_file_reader

    @contextmanager
    def _fail_on_val(self: TableDataset, reader: Any) -> Generator[None]:
        if self is val_ds:
            raise RuntimeError("attach failed")
        with orig_use(self, reader):
            yield

    monkeypatch.setattr(TableDataset, "use_file_reader", _fail_on_val)
    with (
        pytest.raises(RuntimeError, match="attach failed"),
        cached_dataset_files(
            {"train": train_ds, "val": val_ds},
            splits=("train", "val"),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=cache_dir,
        ),
    ):
        pass
    assert list(cache_dir.iterdir()) == []
    assert train_img_enc._file_reader is None
    assert train_ds[0].inputs["image"].shape == (8, 12, 3)


def test_intra_split_copy_failure_restores_earlier_encoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=2)
    cache_dir = tmp_path / "cache"
    orig_copy = copy.copy

    def _fail_on_mask(obj: Any) -> Any:
        if isinstance(obj, MaskEncoder):
            raise TypeError("mask copy failed")
        return orig_copy(obj)

    monkeypatch.setattr(copy, "copy", _fail_on_mask)
    with (
        pytest.raises(TypeError, match="mask copy failed"),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=cache_dir,
        ),
    ):
        pass
    assert list(cache_dir.iterdir()) == []
    # ImageEncoder on the same split must have been restored instead of pointing at the deleted cache file.
    sample = ds[0]
    assert sample.inputs["image"].shape == (8, 12, 3)
    assert sample.targets["seg"].shape == (8, 12)


def test_write_enospc_surfaces_as_data_error_with_dir_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=2)
    cache_dir = tmp_path / "cache"
    orig_ntf = cache_mod.tempfile.NamedTemporaryFile

    class _FullFile:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.name = real.name

        def write(self, data: Any) -> int:
            del data
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            self._real.flush()

        def tell(self) -> int:
            return int(self._real.tell())

        def close(self) -> None:
            self._real.close()

        def __enter__(self) -> _FullFile:
            self._real.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._real.__exit__(*args)

    monkeypatch.setattr(cache_mod.tempfile, "NamedTemporaryFile", lambda **kw: _FullFile(orig_ntf(**kw)))
    with (
        pytest.raises(DataError, match=str(cache_dir)),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=cache_dir,
        ),
    ):
        pass
    assert list(cache_dir.iterdir()) == []


def test_reader_exception_after_metadata_lookup_preserves_original_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=2)

    def _boom(*args: Any, **kwargs: Any) -> np.ndarray[Any, Any]:
        del args, kwargs
        raise DataError("slice decode failed")

    monkeypatch.setattr(cache_mod, "_copy_array_slice", _boom)
    with (
        pytest.raises(DataError, match="slice decode failed"),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=tmp_path / "cache",
        ),
    ):
        _ = ds[0]


def test_load_image_cell_wraps_cv2_error_with_context_and_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = _write_rgb_png(tmp_path / "img.png", (1, 2, 3))
    enc = ImageEncoder("img", root_dir=tmp_path)

    def _cv2_fail(path: str, flags: int) -> Any:
        del path, flags
        raise cv2.error("image pixel limit exceeded")

    monkeypatch.setattr(cv2, "imread", _cv2_fail)
    with pytest.raises(DataError, match=f"ImageEncoder.*{img_path.name}"):
        enc.load({"img": img_path.name})


def test_progress_callback_and_argument_validation(tmp_path: Path) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=3)
    events: list[tuple[int, int]] = []

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="decoded",
        max_bytes=8 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
        on_progress=lambda done, total: events.append((done, total)),
    ) as stats:
        assert stats.files == 6
    assert events
    assert [done for done, _ in events] == sorted(done for done, _ in events)
    assert events[-1] == (6, 6)

    with (
        pytest.raises(ConfigError, match="mode"),
        cached_dataset_files({"train": ds}, splits=("train",), mode="invalid", max_bytes=1024),  # type: ignore[arg-type]
    ):
        pass
    with (
        pytest.raises(ConfigError, match="max_bytes"),
        cached_dataset_files({"train": ds}, splits=("train",), mode="decoded", max_bytes=0),
    ):
        pass
    with (
        pytest.raises(ConfigError, match="workers"),
        cached_dataset_files({"train": ds}, splits=("train",), mode="decoded", max_bytes=1024, workers=0),
    ):
        pass


def _write_exif_jpeg(path: Path) -> Path:
    """Save an asymmetric JPEG with EXIF orientation 6 (rotate 90 CW)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((4, 6, 3), dtype=np.uint8)
    arr[0, 0] = [255, 0, 0]
    arr[0, 5] = [0, 255, 0]
    arr[3, 0] = [0, 0, 255]
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[274] = 6
    img.save(path, format="JPEG", quality=95, exif=exif)
    return path


def test_bytes_cache_parity_for_exif_jpeg_uint16_mask_and_rgb_gray_dedup(tmp_path: Path) -> None:
    exif_path = _write_exif_jpeg(tmp_path / "exif.jpg")
    mask_arr = np.full((6, 4), 1, dtype=np.uint16)
    mask_arr[0, :2] = 0
    mask_arr[2:, 0] = 65535
    mask_path = _write_uint16_mask(tmp_path / "mask16.png", mask_arr)

    frame = pd.DataFrame({"img": [exif_path.name], "mask": [mask_path.name]})
    ds = TableDataset(
        frame,
        inputs={
            "rgb": ImageEncoder("img", root_dir=tmp_path, color_mode="RGB"),
            "gray": ImageEncoder("img", root_dir=tmp_path, color_mode="GRAY"),
        },
        targets={"seg": MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=tmp_path, ignore_index=65535)},
    )
    expected = ds[0]
    assert expected.inputs["rgb"].shape == (6, 4, 3)
    assert expected.inputs["gray"].shape == (6, 4)
    events: list[tuple[int, int]] = []

    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="bytes",
        max_bytes=8 * 1024 * 1024,
        workers=2,
        cache_dir=tmp_path / "cache",
        on_progress=lambda done, total: events.append((done, total)),
    ) as stats:
        # RGB and GRAY share the same raw JPEG entry -> only 2 unique files stored.
        assert stats.files == 2
        assert events[-1] == (3, 3)
        exif_path.unlink()
        mask_path.unlink()

        got = ds[0]
        assert np.array_equal(got.inputs["rgb"], expected.inputs["rgb"])
        assert np.array_equal(got.inputs["gray"], expected.inputs["gray"])
        assert np.array_equal(got.targets["seg"].numpy(), expected.targets["seg"].numpy())

        got.inputs["rgb"][:] = 0
        assert np.array_equal(ds[0].inputs["rgb"], expected.inputs["rgb"])

        prepared = PreparedData(
            datasets={"train": ds},
            info=DatasetInfo(inputs={}, targets={}, split_sizes={"train": len(ds)}),
        )
        summary_stats = collect_dataset_statistics(prepared, include_masks=True)
        seg_data = summary_stats.overall.tasks["seg"]["train"]
        assert isinstance(seg_data, CategoryData)
        assert seg_data.missing == 4


def test_bytes_cache_warming_fails_on_missing_and_empty_source_files(tmp_path: Path) -> None:
    missing_ds = TableDataset(
        pd.DataFrame({"img": ["missing.png"]}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )
    with (
        pytest.raises(DataError, match=r"ImageEncoder.*does not exist.*missing\.png"),
        cached_dataset_files(
            {"train": missing_ds},
            splits=("train",),
            mode="bytes",
            max_bytes=1024 * 1024,
            cache_dir=tmp_path / "cache_missing",
        ),
    ):
        pass
    assert list((tmp_path / "cache_missing").iterdir()) == []

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    empty_ds = TableDataset(
        pd.DataFrame({"img": [empty_file.name]}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )
    with (
        pytest.raises(DataError, match=r"ImageEncoder.*empty.*empty\.png"),
        cached_dataset_files(
            {"train": empty_ds},
            splits=("train",),
            mode="bytes",
            max_bytes=1024 * 1024,
            cache_dir=tmp_path / "cache_empty",
        ),
    ):
        pass
    assert list((tmp_path / "cache_empty").iterdir()) == []


def test_bytes_cache_first_read_fails_on_corrupt_rgb_mask_and_imdecode_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-a-valid-png")
    corrupt_ds = TableDataset(
        pd.DataFrame({"img": [corrupt_file.name]}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )
    cache_corrupt = tmp_path / "cache_corrupt"
    with (
        pytest.raises(DataError, match=r"ImageEncoder.*Could not decode.*corrupt\.png"),
        cached_dataset_files(
            {"train": corrupt_ds},
            splits=("train",),
            mode="bytes",
            max_bytes=1024 * 1024,
            cache_dir=cache_corrupt,
        ) as stats,
    ):
        assert stats.files == 1
        _ = corrupt_ds[0]
    assert list(cache_corrupt.iterdir()) == []

    rgb_mask = _write_rgb_png(tmp_path / "rgb_mask.png", (1, 1, 1))
    mask_ds = TableDataset(
        pd.DataFrame({"mask": [rgb_mask.name]}),
        inputs={},
        targets={"seg": MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=tmp_path)},
    )
    cache_mask = tmp_path / "cache_mask"
    with (
        pytest.raises(DataError, match="single-channel integer image"),
        cached_dataset_files(
            {"train": mask_ds},
            splits=("train",),
            mode="bytes",
            max_bytes=1024 * 1024,
            cache_dir=cache_mask,
        ) as stats,
    ):
        assert stats.files == 1
        _ = mask_ds[0]
    assert list(cache_mask.iterdir()) == []

    good_img = _write_rgb_png(tmp_path / "good.png", (5, 6, 7))
    good_ds = TableDataset(
        pd.DataFrame({"img": [good_img.name]}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={},
    )

    def _imdecode_fail(buf: Any, flags: int) -> Any:
        del buf, flags
        raise cv2.error("imdecode failed")

    monkeypatch.setattr(cv2, "imdecode", _imdecode_fail)
    cache_err = tmp_path / "cache_cv2err"
    with (
        pytest.raises(DataError, match=r"ImageEncoder.*Could not decode.*good\.png.*imdecode failed"),
        cached_dataset_files(
            {"train": good_ds},
            splits=("train",),
            mode="bytes",
            max_bytes=1024 * 1024,
            cache_dir=cache_err,
        ) as stats,
    ):
        assert stats.files == 1
        _ = good_ds[0]
    assert list(cache_err.iterdir()) == []


@pytest.mark.parametrize("mode", ["decoded", "bytes"])
def test_duplicate_fields_preserve_order_budget_flag_and_progress_across_workers(
    tmp_path: Path,
    mode: CacheMode,
) -> None:
    a_path = _write_rgb_png(tmp_path / "a.png", (10, 20, 30), (64, 64))
    b_path = _write_rgb_png(tmp_path / "b.png", (40, 50, 60), (64, 64))
    enc = ImageEncoder("img", root_dir=tmp_path)
    single_ds = TableDataset(pd.DataFrame({"img": [a_path.name]}), inputs={"image": enc}, targets={})
    exact_one = _measure_cache_file_size(single_ds, tmp_path / "measure", mode=mode)

    cases = [
        ([a_path.name, a_path.name], exact_one, 1, False, (2, 2)),
        ([a_path.name, b_path.name, a_path.name, b_path.name], exact_one, 1, True, (1, 4)),
        ([a_path.name, b_path.name, b_path.name], 128, 0, True, None),
    ]
    for names, budget, exp_files, exp_budget_reached, exp_last_progress in cases:
        ds = TableDataset(pd.DataFrame({"img": names}), inputs={"image": enc}, targets={})
        for workers in (1, 4):
            events: list[tuple[int, int]] = []
            with cached_dataset_files(
                {"train": ds},
                splits=("train",),
                mode=mode,
                max_bytes=budget,
                workers=workers,
                cache_dir=tmp_path / f"dup_{len(names)}_{budget}_{workers}",
                on_progress=lambda done, total, out=events: out.append((done, total)),  # type: ignore[misc]
            ) as stats:
                assert stats.files == exp_files
                assert stats.budget_reached is exp_budget_reached
            if exp_last_progress is None:
                assert events == []
            else:
                assert events[-1] == exp_last_progress


@pytest.mark.parametrize("mode", ["decoded", "bytes"])
def test_deferred_row_error_and_missing_column_match_prefix_contract(tmp_path: Path, mode: CacheMode) -> None:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    valid_path = tmp_path / "valid.png"
    Image.fromarray(noise).save(valid_path)
    assert valid_path.stat().st_size > 1024
    enc = ImageEncoder("img", root_dir=tmp_path)
    ds_with_none = TableDataset(pd.DataFrame({"img": [valid_path.name, None]}), inputs={"image": enc}, targets={})

    # Budget holds metadata for 2 entries but cannot fit valid.png -> None error is never reached.
    for workers in (1, 4):
        with cached_dataset_files(
            {"train": ds_with_none},
            splits=("train",),
            mode=mode,
            max_bytes=1024,
            workers=workers,
            cache_dir=tmp_path / f"tiny_{workers}",
        ) as stats:
            assert stats.files == 0
            assert stats.budget_reached

    # With enough budget, the None cell surfaces as DataError (not swallowed).
    with (
        pytest.raises(DataError, match="missing value"),
        cached_dataset_files(
            {"train": ds_with_none},
            splits=("train",),
            mode=mode,
            max_bytes=8 * 1024 * 1024,
            workers=2,
            cache_dir=tmp_path / "big",
        ),
    ):
        pass

    # Missing column surfaces as ConfigError matching ds[0], never raw KeyError.
    missing_col_ds = TableDataset(
        pd.DataFrame({"other": ["x"]}),
        inputs={"image": ImageEncoder("missing_col", root_dir=tmp_path)},
        targets={},
    )
    with (
        pytest.raises(ConfigError, match="not found"),
        cached_dataset_files(
            {"train": missing_col_ds},
            splits=("train",),
            mode=mode,
            max_bytes=1024 * 1024,
            cache_dir=tmp_path / "missing_col",
        ),
    ):
        pass


def test_bytes_cache_stat_precheck_respects_alignment_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = _write_rgb_png(tmp_path / "align.png", (10, 20, 30), (32, 32))
    enc = ImageEncoder("img", root_dir=tmp_path)
    ds = TableDataset(pd.DataFrame({"img": [img_path.name]}), inputs={"image": enc}, targets={})
    exact_one = _measure_cache_file_size(ds, tmp_path / "measure", mode="bytes")

    read_calls = 0
    orig_read_bytes = Path.read_bytes

    def _spy_read_bytes(self: Path) -> bytes:
        nonlocal read_calls
        if self == img_path:
            read_calls += 1
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _spy_read_bytes)
    with cached_dataset_files(
        {"train": ds},
        splits=("train",),
        mode="bytes",
        max_bytes=exact_one - 1,
        workers=1,
        cache_dir=tmp_path / "cache",
    ) as stats:
        assert stats.files == 0
        assert stats.budget_reached
    assert read_calls == 0


def test_ensure_open_wraps_missing_and_truncated_cache_file_as_data_error(tmp_path: Path) -> None:
    ds, _, _, _, _ = _make_pair_dataset(tmp_path, count=2)

    with (
        pytest.raises(DataError, match=r"ImageEncoder.*Could not open cache file"),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=tmp_path / "cache_missing",
        ) as stats,
    ):
        assert stats.path is not None
        stats.path.unlink()
        _ = ds[0]

    with (
        pytest.raises(DataError, match=r"ImageEncoder.*Could not open cache file"),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=8 * 1024 * 1024,
            cache_dir=tmp_path / "cache_trunc",
        ) as stats,
    ):
        assert stats.path is not None
        stats.path.write_bytes(b"short")
        _ = ds[0]


def test_progress_callback_oserror_is_not_masked_as_cache_write_error(tmp_path: Path) -> None:
    img_path = _write_rgb_png(tmp_path / "img.png", (1, 2, 3), (8, 8))
    ds = _img_dataset(tmp_path, [img_path.name])
    cache_dir = tmp_path / "cache"

    def _broken_progress(done: int, total: int) -> None:
        del done, total
        raise OSError("console disconnected")

    with (
        pytest.raises(RuntimeError, match=r"progress callback failed.*console disconnected"),
        cached_dataset_files(
            {"train": ds},
            splits=("train",),
            mode="decoded",
            max_bytes=1024 * 1024,
            cache_dir=cache_dir,
            on_progress=_broken_progress,
        ),
    ):
        pass
    assert list(cache_dir.iterdir()) == []
