"""Unit and pipeline integration tests for MnnExporter."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

pytest.importorskip("MNN")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")

from mlfw.config import ExperimentConfig
from mlfw.core import Category, ComponentCatalog, ConfigError, ExportError, Layout, TargetInfo, TensorInfo
from mlfw.export import DeployableModel, MnnExporter, export_model
from mlfw.models import ImageModel, LinearHead, Model
from mlfw.pipeline import load_builtin_packages, run_experiment
from mlfw.pipeline.export import resolve_task_export
from mlfw.tasks import BinnedRegressionTask, ClassificationTask


class _ReverseNamedTwoInputModel(Model):
    """Uses reverse-alphabetical input names to ensure MNN never reorders inputs or outputs alphabetically."""

    def __init__(self) -> None:
        super().__init__()
        self.proj_z = nn.Linear(4, 8)
        self.proj_a = nn.Linear(4, 8)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": torch.relu(self.proj_z(inputs["z_in"]) - self.proj_a(inputs["a_in"]))}


class _ConvModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 64)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.stem(images).mean(dim=(-2, -1))}


def test_mnn_exporter_validates_options_and_selects_precision_tolerances() -> None:
    fp32 = MnnExporter()
    assert (fp32.atol, fp32.rtol) == (1e-4, 1e-3)

    fp16 = MnnExporter(fp16=True)
    assert (fp16.atol, fp16.rtol) == (1e-2, 1e-2)

    assert MnnExporter(verify=False, fp16=True).verify is False

    invalid_cases: tuple[dict[str, Any], ...] = (
        {"fp16": "yes"},
        {"opset": 0},
        {"generic_names": 1},
        {"verify": False, "atol": 1e-2},
        {"verify": False, "atol": 1e-4},
        {"atol": -1.0},
    )
    for kwargs in invalid_cases:
        with pytest.raises(ConfigError):
            MnnExporter(**kwargs)


def test_mnn_exporter_preserves_reverse_alphabetical_io_order_and_generic_names(tmp_path: Path) -> None:
    model = _ReverseNamedTwoInputModel()
    model.add_head("z_breed", "embedding", LinearHead(8, 3))
    model.add_head("a_age", "embedding", LinearHead(8, 5))

    cls_task = ClassificationTask(TargetInfo("z_breed", classes=("cat", "dog", "fox")))
    age_task = BinnedRegressionTask(TargetInfo("a_age", num_outputs=1, value_range=(0.0, 10.0)), num_bins=5)
    graph = DeployableModel(
        model,
        ["z_in", "a_in"],
        {"z_breed": resolve_task_export(cls_task)[1], "a_age": resolve_task_export(age_task)[1]},
    )
    example = (torch.randn(2, 4), torch.randn(2, 4))

    manifest = export_model(graph, example, {"mnn": MnnExporter(opset=18)}, tmp_path / "domain")
    assert (tmp_path / "domain.mnn").is_file()
    meta = manifest.artifacts[0].metadata
    assert meta["fp16"] is False
    assert meta["input_names"] == ["z_in", "a_in"]
    assert meta["output_names"] == ["z_breed", "a_age"]
    assert manifest.artifacts[0].parity is not None
    assert manifest.artifacts[0].parity.batches == (2, 1)

    generic_manifest = export_model(
        graph,
        example,
        {"mnn": MnnExporter(opset=18, generic_names=True)},
        tmp_path / "generic",
    )
    assert generic_manifest.artifacts[0].metadata["input_names"] == ["input_0", "input_1"]
    assert generic_manifest.artifacts[0].metadata["output_names"] == ["output_0", "output_1"]


def test_mnn_exporter_fp16_compresses_weights_and_passes_verification(tmp_path: Path) -> None:
    model = _ConvModel()
    model.add_head("cls", "embedding", LinearHead(64, 4))

    class _Softmax(nn.Module):
        def forward(self, tensor: Tensor) -> Tensor:
            return tensor.softmax(dim=1)

    graph = DeployableModel(model, ["image"], {"cls": _Softmax()})
    example = (torch.randn(2, 3, 16, 16),)

    export_model(graph, example, {"mnn": MnnExporter(fp16=False)}, tmp_path / "fp32")
    fp16_manifest = export_model(graph, example, {"mnn": MnnExporter(fp16=True)}, tmp_path / "fp16")

    fp32_size = (tmp_path / "fp32.mnn").stat().st_size
    fp16_size = (tmp_path / "fp16.mnn").stat().st_size
    assert fp16_size < fp32_size * 0.65
    assert fp16_manifest.artifacts[0].metadata["fp16"] is True
    assert fp16_manifest.artifacts[0].parity is not None
    assert fp16_manifest.artifacts[0].parity.within_tolerance


def test_mnn_exporter_wraps_corrupt_file_in_export_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.mnn"
    corrupt.write_text("not-an-mnn-file", encoding="utf-8")
    with pytest.raises(ExportError, match="Failed to load MNN model"):
        MnnExporter().load(corrupt)


def test_mnn_exporter_supports_int32_inputs(tmp_path: Path) -> None:
    class _IntInputModel(Model):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 2)

        @property
        def feature_info(self) -> Mapping[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 2)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {"pooled": self.proj(inputs["ids"].float())}

    model = _IntInputModel()
    model.add_head("cls", "embedding", LinearHead(2, 3))
    graph = DeployableModel(model, ["ids"], ["cls"])
    example = (torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32),)

    manifest = export_model(graph, example, {"mnn": MnnExporter(opset=18)}, tmp_path / "int_mnn")
    assert manifest.inputs[0].dtype == "int32"
    assert manifest.artifacts[0].parity is not None
    assert manifest.artifacts[0].parity.within_tolerance


def test_pipeline_exports_all_four_backends_together(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.MODELS).register("tiny_conv")(_ConvModel)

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
        "run": {"name": "all-four", "seed": 42, "output_dir": str(tmp_path / "run")},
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
            "mnn": {"_target_": "mnn", "fp16": True, "generic_names": True},
        },
    }

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert set(result.exported) == {"onnx", "pt2", "mnn"}
    for path in result.exported.values():
        assert path.is_file()
