"""End-to-end multi-task run verifying SampleGrid produces separate per-stage HTML pages."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from mlfw.callbacks.samples import SampleGrid
from mlfw.config import load_config
from mlfw.core import Category, ComponentCatalog, ConfigError, Curve, ExperimentTracker, HtmlTracker, Matrix
from mlfw.pipeline import load_builtin_packages, run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


class _HtmlRecordingTracker(ExperimentTracker, HtmlTracker):
    def __init__(self) -> None:
        self.pages: list[tuple[str, str, str, int]] = []
        self.finishes: list[bool] = []

    def start(self, config: Mapping[str, Any]) -> None:
        pass

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        pass

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        pass

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        pass

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        self.pages.append((title, series, html, step))

    def finish(self, *, failed: bool) -> None:
        self.finishes.append(failed)


def _extract_payload(html_doc: str) -> dict[str, Any]:
    assert html_doc.startswith("<!doctype html>")
    assert not re.search(r'(src|href)\s*=\s*["\']https?://', html_doc)
    match = re.search(r'<script id="mlviz-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
    assert match is not None
    payload: dict[str, Any] = json.loads(match.group(1))
    return payload


def _decode_data_uri(uri: str) -> np.ndarray[Any, Any]:
    _header, encoded = uri.split(",", 1)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
        return np.asarray(img.convert("RGB"))


def test_multitask_samples_callback_logs_separate_stage_html_pages(
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    base_path = classification_config()
    raw = yaml.safe_load(base_path.read_text())
    manifest_path = Path(raw["data"]["source"]["path"])
    manifest = pd.read_csv(manifest_path)

    mask = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    manifest["mask"] = "mask.png"
    manifest["attrs"] = [
        "indoor,outdoor" if idx % 3 == 0 else ("indoor" if idx % 2 == 0 else "outdoor") for idx in range(len(manifest))
    ]
    manifest["age"] = [float(idx + 1) for idx in range(len(manifest))]
    manifest.to_csv(manifest_path, index=False)

    for transform in raw["transforms"].values():
        transform["steps"].insert(0, {"_target_": "Resize", "height": 16, "width": 16})
    raw["model"] = {
        "_target_": "smp",
        "arch": "unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
    }
    raw["tasks"]["attrs"] = {
        "_target_": "multilabel",
        "weight": 0.5,
        "target_encoder": {
            "_target_": "multilabel",
            "column": "attrs",
            "classes": ["indoor", "outdoor"],
        },
    }
    raw["tasks"]["mask"] = {
        "_target_": "segmentation",
        "weight": 0.5,
        "target_encoder": {
            "_target_": "mask",
            "column": "mask",
            "root_dir": str(tmp_path),
            "classes": ["bg", "pet"],
        },
    }
    raw["tasks"]["age"] = {
        "_target_": "regression",
        "weight": 0.5,
        "target_encoder": {
            "_target_": "continuous",
            "column": "age",
        },
    }
    raw["tracking"] = {"team": {"_target_": "record_html"}}
    raw["callbacks"] = {
        "samples": {
            "_target_": "samples",
            "num_images": 4,
            "every_n_epochs": 1,
            "title": "multitask_preview",
        }
    }
    raw["training"].update(
        max_epochs=1,
        enable_checkpointing=False,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=1,
    )
    config_path = write_yaml("samples_mt.yaml", yaml.safe_dump(raw))

    tracker = _HtmlRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_html")(lambda: tracker)

    with pytest.raises(ConfigError, match=r"callbacks\.samples.*tracking"):
        build_experiment(load_config(config_path, ["tracking.team=null"]), catalog=catalog)

    run_experiment(load_config(config_path), catalog=catalog)
    assert tracker.finishes == [False]

    # Default stages = (train, val, test), logged as 3 separate self-contained HTML reports.
    series_list = [series for _title, series, _html, _step in tracker.pages]
    assert series_list == ["train", "val", "test"]
    assert [step for _title, _series, _html, step in tracker.pages] == [0, 0, 1]
    for title, series, html_doc, _step in tracker.pages:
        assert title == f"multitask_preview/{series}"
        payload = _extract_payload(html_doc)
        assert payload["title"] == f"multitask_preview · {series}"
        assert payload["sample_count"] > 0
        group_names = {grp["group"] for grp in payload["groups"]}
        assert {"shade", "attrs", "mask", "age"} <= group_names

        sample = payload["samples"][0]
        assert sample["source"] is not None
        assert sample["width"] == 16 and sample["height"] == 16
        assert sample["overlays"]
        assert "shade/correct" in sample["metadata"]
        assert "attrs/correct" in sample["metadata"]
        assert "mask/iou" in sample["metadata"]
        assert "age/mae" in sample["metadata"]


@pytest.mark.parametrize("order", [("left", "right"), ("right", "left")])
def test_sample_grid_selects_model_input_not_first_image_input(
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    order: tuple[str, str],
) -> None:
    left_path = tmp_path / "left.png"
    right_path = tmp_path / "right.png"
    Image.fromarray(np.full((8, 8, 3), 32, dtype=np.uint8)).save(left_path)
    Image.fromarray(np.full((8, 8, 3), 233, dtype=np.uint8)).save(right_path)

    rows = [
        {"left": str(left_path), "right": str(right_path), "label": "cat", "split": split}
        for split in ("train", "train", "val", "test")
    ]
    manifest = tmp_path / "two_inputs.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    inputs_cfg = {name: {"_target_": "image", "column": name} for name in order}
    raw: dict[str, Any] = {
        "run": {"project": "two-img", "name": "run", "output_dir": str(tmp_path / "run"), "test": False},
        "data": {
            "source": {"_target_": "table", "path": str(manifest)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": inputs_cfg,
            "loader": {"batch_size": 2, "num_workers": 0},
        },
        "transforms": {
            stage: {
                "_target_": "albumentations",
                "steps": [{"_target_": "ToFloat"}, {"_target_": "ToTensorV2"}],
            }
            for stage in ("train", "val", "test")
        },
        "model": {
            "_target_": "timm",
            "model_name": "resnet18",
            "pretrained": False,
            "inputs": "right",
        },
        "tasks": {
            "label": {
                "_target_": "binary_classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            }
        },
        "training": {
            "optimizer": {"_target_": "SGD", "lr": 0.0},
            "max_epochs": 1,
            "accelerator": "cpu",
            "enable_checkpointing": False,
            "num_sanity_val_steps": 0,
        },
        "tracking": {"team": {"_target_": "record_html"}},
        "callbacks": {
            "samples": {
                "_target_": "samples",
                "num_images": 1,
                "every_n_epochs": 1,
                "stages": ["val"],
                "image_format": "png",
            }
        },
    }
    cfg_path = write_yaml(f"two_inputs_{order[0]}.yaml", yaml.safe_dump(raw, sort_keys=False))
    tracker = _HtmlRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_html")(lambda: tracker)

    run_experiment(load_config(cfg_path), catalog=catalog)
    assert len(tracker.pages) == 1
    sample = _extract_payload(tracker.pages[0][2])["samples"][0]
    assert sample["source"] == str(right_path)
    decoded = _decode_data_uri(sample["photo_uri"])
    assert tuple(int(v) for v in decoded[0, 0]) == (233, 233, 233)


def test_sample_grid_preserves_index_column_and_factory_sources(
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.fromarray(np.full((8, 8, 3), 50, dtype=np.uint8)).save(img_a)
    Image.fromarray(np.full((8, 8, 3), 150, dtype=np.uint8)).save(img_b)

    manifest = tmp_path / "index_col.csv"
    pd.DataFrame(
        [
            {"index": str(img_a), "label": "cat", "split": "train"},
            {"index": str(img_b), "label": "dog", "split": "train"},
            {"index": str(img_a), "label": "cat", "split": "val"},
            {"index": str(img_b), "label": "dog", "split": "val"},
        ]
    ).to_csv(manifest, index=False)

    base: dict[str, Any] = {
        "run": {"project": "idx-col", "name": "run", "output_dir": str(tmp_path / "run_cls"), "test": False},
        "data": {
            "source": {"_target_": "table", "path": str(manifest)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": {"image": {"_target_": "image", "column": "index"}},
            "loader": {"batch_size": 2, "num_workers": 0},
        },
        "transforms": {
            stage: {"_target_": "albumentations", "steps": [{"_target_": "ToFloat"}, {"_target_": "ToTensorV2"}]}
            for stage in ("train", "val", "test")
        },
        "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
        "tasks": {
            "label": {
                "_target_": "binary_classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            }
        },
        "training": {
            "optimizer": {"_target_": "SGD", "lr": 0.0},
            "max_epochs": 1,
            "accelerator": "cpu",
            "enable_checkpointing": False,
            "num_sanity_val_steps": 0,
        },
        "tracking": {"team": {"_target_": "record_html"}},
        "callbacks": {"samples": {"_target_": "samples", "num_images": 2, "every_n_epochs": 1, "stages": ["val"]}},
    }

    cls_tracker = _HtmlRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_html")(lambda: cls_tracker)
    catalog.registry(Category.CALLBACKS).register("samples_factory")(
        lambda: SampleGrid(num_images=2, every_n_epochs=1, stages=("val",))
    )

    cls_cfg = write_yaml("index_cls.yaml", yaml.safe_dump(base))
    run_experiment(load_config(cls_cfg), catalog=catalog)
    cls_samples = _extract_payload(cls_tracker.pages[0][2])["samples"]
    assert [s["id"] for s in cls_samples] == ["#0", "#1"]
    assert [s["source"] for s in cls_samples] == [str(img_a), str(img_b)]

    fac_tracker = _HtmlRecordingTracker()
    catalog.registry(Category.TRACKING).register("record_html_fac")(lambda: fac_tracker)
    base["run"]["output_dir"] = str(tmp_path / "run_fac")
    base["tracking"] = {"team": {"_target_": "record_html_fac"}}
    base["callbacks"] = {"samples": {"_target_": "samples_factory"}}
    fac_cfg = write_yaml("index_fac.yaml", yaml.safe_dump(base))
    run_experiment(load_config(fac_cfg), catalog=catalog)
    fac_samples = _extract_payload(fac_tracker.pages[0][2])["samples"]
    assert [s["id"] for s in fac_samples] == ["#0", "#1"]
    assert [s["source"] for s in fac_samples] == [str(img_a), str(img_b)]


@pytest.mark.parametrize("every_n_epochs", [1, 2])
def test_sample_grid_random_batch_resume_parity(
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    every_n_epochs: int,
) -> None:
    img = tmp_path / "sample.png"
    Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8)).save(img)

    rows = [{"image": str(img), "label": "cat" if i % 2 == 0 else "dog", "split": "train"} for i in range(4)]
    rows += [{"image": str(img), "label": "cat" if i % 2 == 0 else "dog", "split": "val"} for i in range(6)]
    manifest = tmp_path / "resume_samples.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    def make_raw(out_dir: Path, max_epochs: int, resume: str | None = None) -> dict[str, Any]:
        return {
            "run": {
                "project": "resume-grid",
                "name": "run",
                "seed": 42,
                "output_dir": str(out_dir),
                "test": False,
                "resume": resume,
            },
            "data": {
                "source": {"_target_": "table", "path": str(manifest)},
                "split": {"_target_": "column", "column": "split"},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                stage: {"_target_": "albumentations", "steps": [{"_target_": "ToFloat"}, {"_target_": "ToTensorV2"}]}
                for stage in ("train", "val", "test")
            },
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "tasks": {
                "label": {
                    "_target_": "binary_classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
                }
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.01},
                "max_epochs": max_epochs,
                "accelerator": "cpu",
                "num_sanity_val_steps": 0,
            },
            "tracking": {"team": {"_target_": "record_html"}},
            "callbacks": {
                "ckpt": {"_target_": "ModelCheckpoint", "dirpath": str(out_dir / "ckpt"), "save_last": True},
                "samples": {
                    "_target_": "samples",
                    "num_images": 1,
                    "every_n_epochs": every_n_epochs,
                    "batch_index": "random",
                    "stages": ["val"],
                },
            },
        }

    def run_and_collect(cfg_path: Path) -> list[tuple[int, str]]:
        tracker = _HtmlRecordingTracker()
        catalog = load_builtin_packages(ComponentCatalog())
        catalog.registry(Category.TRACKING).register("record_html")(lambda: tracker)
        run_experiment(load_config(cfg_path), catalog=catalog)
        return [
            (step, _extract_payload(html_doc)["samples"][0]["id"]) for _title, _series, html_doc, step in tracker.pages
        ]

    cont_cfg = write_yaml(
        f"cont_{every_n_epochs}.yaml",
        yaml.safe_dump(make_raw(tmp_path / f"cont_{every_n_epochs}", 3)),
    )
    continuous = run_and_collect(cont_cfg)

    part1_dir = tmp_path / f"part1_{every_n_epochs}"
    part1_cfg = write_yaml(f"part1_{every_n_epochs}.yaml", yaml.safe_dump(make_raw(part1_dir, 1)))
    first = run_and_collect(part1_cfg)

    last_ckpt = str(part1_dir / "ckpt" / "last.ckpt")
    part2_cfg = write_yaml(
        f"part2_{every_n_epochs}.yaml",
        yaml.safe_dump(make_raw(tmp_path / f"part2_{every_n_epochs}", 3, resume=last_ckpt)),
    )
    second = run_and_collect(part2_cfg)

    expected_steps = [0, 1, 2] if every_n_epochs == 1 else [0, 2]
    assert [step for step, _sample_id in continuous] == expected_steps
    assert first + second == continuous
