"""End-to-end tests verifying mmap file cache hits, parity, lifecycle boundaries, and failure cleanup."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

import mlfw.pipeline.experiment as exp_mod
from e2e.conftest import HtmlRecordingTracker, extract_html_payload
from mlfw.config import load_config
from mlfw.core import Category, ComponentCatalog, ConfigError
from mlfw.pipeline import (
    evaluate_checkpoint,
    export_checkpoint,
    load_builtin_packages,
    run_experiment,
    validate_experiment,
)
from mlfw.training import TrainingModule

pytestmark = pytest.mark.e2e


def _build_cache_e2e_config(
    base_path: Path,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    *,
    name: str,
    cache: dict[str, Any] | None,
    num_workers: int = 0,
    include_export: bool = False,
    with_html_tracker: bool = False,
) -> Path:
    raw = yaml.safe_load(base_path.read_text())
    manifest_path = Path(raw["data"]["source"]["path"])
    manifest = pd.read_csv(manifest_path)

    # Make fixture images asymmetric so HorizontalFlip produces distinct pixels.
    image_dir = Path(raw["data"]["inputs"]["image"]["root_dir"])
    for idx, rel in enumerate(manifest["path"]):
        img_path = image_dir / rel
        pixels = np.zeros((16, 16, 3), dtype=np.uint8)
        pixels[:, :8, 0] = (idx * 17 + 10) % 256
        pixels[:, 8:, 2] = (idx * 31 + 200) % 256
        Image.fromarray(pixels).save(img_path)

    mask_path = tmp_path / "mask.png"
    if not mask_path.exists():
        mask = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2
        Image.fromarray(mask).save(mask_path)
    manifest["mask"] = "mask.png"
    manifest.to_csv(manifest_path, index=False)

    raw["run"]["name"] = name
    raw["run"]["output_dir"] = str(tmp_path / f"out_{name}")
    loader = raw["data"]["loader"]
    # Reuse validation workers between Lightning's sanity check and validation.
    loader.update(num_workers=num_workers, persistent_workers=bool(num_workers))
    if num_workers and sys.platform == "darwin":
        # macOS spawn can spend several seconds per worker on shutdown. Unit tests cover spawn separately.
        loader["multiprocessing_context"] = "forkserver"
    if cache is not None:
        raw["data"]["cache"] = cache
    if not num_workers:
        # Without a DataLoader worker, Albumentations needs its own seed for repeatable flips.
        raw["transforms"]["train"]["seed"] = raw["run"]["seed"]
    raw["transforms"]["train"]["steps"].insert(0, {"_target_": "HorizontalFlip", "p": 0.5})
    raw["model"] = {"_target_": "smp", "arch": "unet", "encoder_name": "resnet18", "encoder_weights": None}
    raw["tasks"]["mask"] = {
        "_target_": "segmentation",
        "weight": 0.5,
        "target_encoder": {"_target_": "mask", "column": "mask", "root_dir": str(tmp_path), "classes": ["bg", "pet"]},
    }
    raw["callbacks"] = {
        "checkpoint": {"_target_": "ModelCheckpoint", "monitor": "val/loss", "mode": "min"},
        "summary": {"_target_": "dataset_summary", "include_masks": True},
    }
    if with_html_tracker:
        raw["tracking"] = {"rec": {"_target_": "record_html"}}
    raw["training"].update(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        limit_test_batches=1,
    )
    if include_export:
        raw["export"] = {"pt2": {"_target_": "pt2"}}
    return write_yaml(f"cache_e2e_{name}.yaml", yaml.safe_dump(raw))


def _make_html_catalog() -> tuple[ComponentCatalog, list[HtmlRecordingTracker]]:
    recorded: list[HtmlRecordingTracker] = []

    def _build_tracker() -> HtmlRecordingTracker:
        tracker = HtmlRecordingTracker()
        recorded.append(tracker)
        return tracker

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_html")(_build_tracker)
    return catalog, recorded


@pytest.mark.parametrize("num_workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_run_experiment_with_mmap_cache_matches_uncached_and_cleans_up(
    num_workers: int,
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_path = classification_config()
    raw = yaml.safe_load(base_path.read_text())
    image_dir = Path(raw["data"]["inputs"]["image"]["root_dir"])
    hidden_image_dir = tmp_path / "hidden_images"
    mask_path = tmp_path / "mask.png"
    hidden_mask_path = tmp_path / "hidden_mask.png"

    orig_step = TrainingModule.training_step
    orig_fit = lightning.Trainer.fit
    recorded_indices: list[list[int]] = []

    def _spy_step(self: TrainingModule, batch: Any, batch_idx: int) -> Any:
        recorded_indices.append(list(batch.meta["index"]))
        return orig_step(self, batch, batch_idx)

    monkeypatch.setattr(TrainingModule, "training_step", _spy_step)

    catalog, trackers = _make_html_catalog()
    recorded_indices.clear()
    uncached_cfg = load_config(
        _build_cache_e2e_config(
            base_path,
            write_yaml,
            tmp_path,
            name="uncached",
            cache=None,
            num_workers=num_workers,
            with_html_tracker=True,
        ),
    )
    uncached = run_experiment(uncached_cfg, catalog=catalog)
    uncached_indices = list(recorded_indices)
    assert uncached_indices

    for mode in ("decoded", "bytes"):
        cache_dir = tmp_path / f"cache_{mode}"
        cached_cfg = load_config(
            _build_cache_e2e_config(
                base_path,
                write_yaml,
                tmp_path,
                name=f"cached_{mode}",
                cache={
                    "mode": mode,
                    "max_gib": 0.5,
                    "workers": 2,
                    "splits": ["train", "val", "test"],
                    "dir": str(cache_dir),
                },
                num_workers=num_workers,
                with_html_tracker=True,
            ),
        )
        moved = False

        def _hide_sources_then_fit(self: lightning.Trainer, *args: Any, **kwargs: Any) -> Any:
            nonlocal moved
            # Prove real cache hits across fit, DatasetSummary(include_masks=True), and test.
            image_dir.rename(hidden_image_dir)
            mask_path.rename(hidden_mask_path)
            moved = True
            return orig_fit(self, *args, **kwargs)

        monkeypatch.setattr(lightning.Trainer, "fit", _hide_sources_then_fit)
        recorded_indices.clear()
        try:
            cached = run_experiment(cached_cfg, catalog=catalog)
        finally:
            monkeypatch.setattr(lightning.Trainer, "fit", orig_fit)
            if moved:
                if hidden_image_dir.exists():
                    hidden_image_dir.rename(image_dir)
                if hidden_mask_path.exists():
                    hidden_mask_path.rename(mask_path)

        assert moved
        assert cache_dir.exists()
        assert list(cache_dir.iterdir()) == []
        assert recorded_indices == uncached_indices
        assert set(cached.metrics) == set(uncached.metrics)
        for key, expected_val in uncached.metrics.items():
            assert cached.metrics[key] == pytest.approx(expected_val, rel=1e-6, abs=1e-6)

        # Verify DatasetSummary collected mask pixel stats from cache while sources were hidden.
        html_doc = trackers[-1].pages[-1][2]
        payload = extract_html_payload(html_doc, script_id="mlviz-summary-data")
        mask_train = payload["overall"]["tasks"]["mask"]["train"]
        assert mask_train["total"] > 0


def test_cache_dir_untouched_by_validate_test_export_and_build_error(
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    base_path = classification_config()
    train_cfg = load_config(
        _build_cache_e2e_config(base_path, write_yaml, tmp_path, name="ckpt_src", cache=None),
    )
    trained = run_experiment(train_cfg)
    assert trained.best_checkpoint is not None

    cache_dir = tmp_path / "must_not_exist"
    cfg = load_config(
        _build_cache_e2e_config(
            base_path,
            write_yaml,
            tmp_path,
            name="readonly_ops",
            cache={"mode": "decoded", "dir": str(cache_dir)},
            include_export=True,
        ),
    )

    validate_experiment(cfg)
    assert not cache_dir.exists()

    evaluate_checkpoint(cfg, checkpoint=trained.best_checkpoint)
    assert not cache_dir.exists()

    export_checkpoint(cfg, checkpoint=trained.best_checkpoint, output_dir=tmp_path / "exported")
    assert not cache_dir.exists()

    bad_cfg = load_config(
        _build_cache_e2e_config(
            base_path,
            write_yaml,
            tmp_path,
            name="bad_build",
            cache={"mode": "decoded", "dir": str(cache_dir)},
        ),
        overrides=[
            f"run.checkpoint={trained.best_checkpoint}",
            "run.allow_missing=[nonexistent_module]",
        ],
    )
    with pytest.raises(ConfigError, match="nonexistent_module"):
        run_experiment(bad_cfg)
    assert not cache_dir.exists()


_FAILURE_TARGETS: dict[str, tuple[Any, str]] = {
    "fit": (lightning.Trainer, "fit"),
    "test": (lightning.Trainer, "test"),
    "export": (exp_mod, "export_assembled_model"),
}


@pytest.mark.parametrize("failure_stage", list(_FAILURE_TARGETS))
def test_cache_cleaned_up_on_fit_test_or_post_fit_export_failure(
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    target_obj, attr_name = _FAILURE_TARGETS[failure_stage]
    cache_dir = tmp_path / f"cache_fail_{failure_stage}"
    cfg = load_config(
        _build_cache_e2e_config(
            classification_config(),
            write_yaml,
            tmp_path,
            name=f"fail_{failure_stage}",
            cache={"mode": "decoded", "dir": str(cache_dir)},
            include_export=failure_stage == "export",
        ),
    )

    def _fail(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        assert list(cache_dir.iterdir())
        raise RuntimeError(f"{failure_stage} boom")

    monkeypatch.setattr(target_obj, attr_name, _fail)
    with pytest.raises(RuntimeError, match=f"{failure_stage} boom"):
        run_experiment(cfg)
    assert cache_dir.exists()
    assert list(cache_dir.iterdir()) == []
