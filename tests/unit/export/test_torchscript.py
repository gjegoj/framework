"""Unit and pipeline tests for TorchScriptExporter."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from mlfw.config import ExperimentConfig
from mlfw.core import Category, ComponentCatalog, ExportError, Layout, TargetInfo, TensorInfo
from mlfw.export import DeployableModel, TorchScriptExporter, export_model
from mlfw.models import ImageModel, LinearHead, Model
from mlfw.pipeline import load_builtin_packages, run_experiment
from mlfw.pipeline.export import resolve_task_export
from mlfw.tasks import BinnedRegressionTask, ClassificationTask


class _TwoInputModel(Model):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU())

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": self.block(inputs["left"] + inputs["right"])}


class _FrozenBatchModel(Model):
    """Deliberately bakes the traced batch size as a Python int constant to prove batch=1 verification catches it."""

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        x = inputs["x"]
        baked_rows = int(x.shape[0])
        return {"pooled": x + torch.ones(baked_rows, 4)}


class _TinyConvModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.conv(images).mean(dim=(-2, -1))}


def test_torchscript_exporter_round_trips_without_jit_deprecation_spam(tmp_path: Path) -> None:
    model = _TwoInputModel()
    model.add_head("breed", "embedding", LinearHead(8, 3))
    model.add_head("age", "embedding", LinearHead(8, 5))

    cls_task = ClassificationTask(TargetInfo("breed", classes=("cat", "dog", "fox")))
    age_task = BinnedRegressionTask(TargetInfo("age", num_outputs=1, value_range=(0.0, 10.0)), num_bins=5)
    graph = DeployableModel(
        model,
        ["left", "right"],
        {"breed": resolve_task_export(cls_task)[1], "age": resolve_task_export(age_task)[1]},
    )
    example = (torch.randn(2, 4), torch.randn(2, 4))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manifest = export_model(graph, example, {"ts": TorchScriptExporter()}, tmp_path / "model")

    jit_warnings = [item for item in caught if "`torch.jit." in str(item.message)]
    assert not jit_warnings
    assert (tmp_path / "model.pt").is_file()
    assert manifest.artifacts[0].file == "model.pt"
    assert manifest.artifacts[0].parity is not None
    assert manifest.artifacts[0].parity.batches == (2, 1)


def test_torchscript_verification_catches_baked_batch_size_at_batch_one(tmp_path: Path) -> None:
    bad_model = _FrozenBatchModel()
    bad_model.add_head("out", "embedding", LinearHead(4, 2))
    graph = DeployableModel(bad_model, ["x"], ["out"])
    example = (torch.randn(2, 4),)

    with pytest.raises(ExportError, match=r"has shape \(2, 2\) at batch size 1, expected \(1, 2\)"):
        export_model(graph, example, {"ts": TorchScriptExporter()}, tmp_path / "frozen")


def test_torchscript_exporter_wraps_corrupt_load_in_export_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not-a-torchscript-archive", encoding="utf-8")
    with pytest.raises(ExportError, match="Failed to load TorchScript archive"):
        TorchScriptExporter().load(corrupt)


def test_pipeline_exports_onnx_pt2_and_torchscript_together(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.MODELS).register("tiny_conv")(_TinyConvModel)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for idx in range(8):
        img_path = img_dir / f"{idx}.png"
        Image.fromarray(np.full((16, 16, 3), (idx * 30) % 255, dtype=np.uint8)).save(img_path)
        rows.append({"image_path": str(img_path), "label": "cat" if idx % 2 == 0 else "dog"})
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipeline = {
        "_target_": "albumentations",
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload: dict[str, Any] = {
        "run": {"name": "all-three", "seed": 42, "output_dir": str(tmp_path / "run")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.0, "seed": 42},
            "inputs": {"image": {"_target_": "image", "column": "image_path"}},
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "transforms": {"train": pipeline, "val": pipeline},
        "model": {"_target_": "tiny_conv"},
        "tasks": {
            "label": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            }
        },
        "training": {
            "optimizer": {"_target_": "AdamW", "lr": 1e-2},
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
        },
        "export": {
            "onnx": {"_target_": "onnx", "opset": 18},
            "pt2": {"_target_": "pt2"},
            "torchscript": {"_target_": "torchscript"},
        },
    }

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert set(result.exported) == {"onnx", "pt2", "torchscript"}
    for path in result.exported.values():
        assert path.is_file()
