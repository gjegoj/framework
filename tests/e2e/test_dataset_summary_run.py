"""End-to-end test verifying DatasetSummary callback logs Rich tables and HTML report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from e2e.conftest import HtmlRecordingTracker, extract_html_payload
from mlfw.config import load_config
from mlfw.core import Category, ComponentCatalog
from mlfw.pipeline import load_builtin_packages, run_experiment

pytestmark = pytest.mark.e2e


def _build_summary_e2e_config(
    base_path: Path,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    *,
    include_masks: bool,
) -> Path:
    raw = yaml.safe_load(base_path.read_text())
    manifest_path = Path(raw["data"]["source"]["path"])
    manifest = pd.read_csv(manifest_path)

    mask = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    manifest["mask"] = "mask.png"
    manifest["age"] = [float(idx + 1) for idx in range(len(manifest))]
    manifest["pid"] = [f"id_{idx}" for idx in range(len(manifest))]
    manifest["_source"] = ["clinic" if idx % 2 == 0 else "web" for idx in range(len(manifest))]
    # Leak one training identity into val (cross-source: train in clinic, val in web).
    val_web_idx = manifest[(manifest["split"] == "val") & (manifest["_source"] == "web")].index[0]
    train_clinic_id = manifest[(manifest["split"] == "train") & (manifest["_source"] == "clinic")]["pid"].iloc[0]
    manifest.loc[val_web_idx, "pid"] = train_clinic_id
    manifest.to_csv(manifest_path, index=False)

    for transform in raw["transforms"].values():
        transform["steps"].insert(0, {"_target_": "Resize", "height": 16, "width": 16})
    raw["model"] = {"_target_": "smp", "arch": "unet", "encoder_name": "resnet18", "encoder_weights": None}
    raw["tasks"]["mask"] = {
        "_target_": "segmentation",
        "weight": 0.5,
        "target_encoder": {"_target_": "mask", "column": "mask", "root_dir": str(tmp_path), "classes": ["bg", "pet"]},
    }
    raw["tasks"]["age"] = {
        "_target_": "regression",
        "weight": 0.5,
        "target_encoder": {"_target_": "continuous", "column": "age"},
    }
    raw["tasks"]["pid"] = {
        "_target_": "metric_learning",
        "weight": 0.5,
        "embedding_dim": 8,
        "target_encoder": {"_target_": "identity", "column": "pid"},
    }
    raw["tracking"] = {"team": {"_target_": "record_html"}}
    raw["callbacks"] = {"summary": {"_target_": "dataset_summary", "include_masks": include_masks, "title": "dataset"}}
    raw["training"].update(
        max_epochs=1, enable_checkpointing=False, limit_train_batches=1, limit_val_batches=1, limit_test_batches=1
    )
    return write_yaml(f"ds_summary_{include_masks}.yaml", yaml.safe_dump(raw))


@pytest.mark.parametrize("include_masks", [False, True])
def test_dataset_summary_multisource_multitask_e2e(
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    include_masks: bool,
) -> None:
    config_path = _build_summary_e2e_config(classification_config(), write_yaml, tmp_path, include_masks=include_masks)

    tracker = HtmlRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_html")(lambda: tracker)

    cfg = load_config(config_path)
    run_experiment(cfg, catalog=catalog)

    assert len(tracker.pages) == 1
    title, series, html_doc, step = tracker.pages[0]
    assert (title, series, step) == ("dataset/summary", "summary", 0)

    payload = extract_html_payload(html_doc, script_id="mlviz-summary-data")
    assert [src["name"] for src in payload["sources"]] == ["clinic", "web"]
    task_names = {item["name"] for item in payload["tasks"]}
    assert {"shade", "age", "pid"} <= task_names
    assert ("mask" in task_names) is include_masks

    # Verify exact pixel counts for the 16x16 checkerboard (128 pixels per class per row).
    if include_masks:
        mask_splits = payload["overall"]["tasks"]["mask"]
        for split_name, n_rows in payload["overall"]["splits"].items():
            assert mask_splits[split_name]["counts"] == {"bg": 128 * n_rows, "pet": 128 * n_rows}
            assert mask_splits[split_name]["total"] == 256 * n_rows
            assert mask_splits[split_name]["missing"] == 0

    # Verify cross-source leak is caught inside the filtered 'web' source slice.
    web_slice = next(src["slice"] for src in payload["sources"] if src["name"] == "web")
    assert web_slice["tasks"]["pid"]["val"]["overlap_with_train"] == 1
    assert web_slice["overviews"]["pid"]["severity"] == "bad"
    assert "val: 1" in web_slice["overviews"]["pid"]["alerts"][0]["text"]

    # Verify shared bin edges across splits for continuous and identity targets.
    age_splits = payload["overall"]["tasks"]["age"]
    assert age_splits["train"]["bin_edges"] == age_splits["val"]["bin_edges"]
    pid_splits = payload["overall"]["tasks"]["pid"]
    assert pid_splits["train"]["bin_edges"] == pid_splits["val"]["bin_edges"]

    run_log = (cfg.run.output_dir / "run.log").read_text(encoding="utf-8")
    assert "Dataset" in run_log
    assert "clinic" in run_log
    assert "web" in run_log
    assert "Total" in run_log
    assert "DatasetSummary [pid]: Train overlap: val: 1" in run_log
    assert " Sources " not in run_log
    assert " Tasks " not in run_log
    if not include_masks:
        assert "skipped mask pixel stats" in run_log
