"""Unit and pipeline integration tests for OnnxExporter."""

from __future__ import annotations

import json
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
from mlfw.core import Category, ComponentCatalog, ConfigError, ExportError, Layout, TargetInfo, TensorInfo
from mlfw.export import DeployableModel, OnnxExporter, export_model
from mlfw.models import ImageModel, LinearHead, Model
from mlfw.pipeline import export_checkpoint, load_builtin_packages, run_experiment
from mlfw.pipeline.export import resolve_task_export
from mlfw.tasks import BinnedRegressionTask, ClassificationTask

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")


class _TwoInputModel(Model):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(4, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
        )
        with torch.no_grad():
            bn = self.block[1]
            assert isinstance(bn, nn.BatchNorm1d)
            assert bn.running_mean is not None and bn.running_var is not None
            bn.running_mean.normal_()
            bn.running_var.uniform_(0.5, 2.0)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": self.block(inputs["left"] + inputs["right"])}


class _TinyConvModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 4, kernel_size=3, padding=1), nn.BatchNorm2d(4), nn.ReLU())

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.stem(images).mean(dim=(-2, -1))}


def _make_multitask_graph() -> DeployableModel:
    model = _TwoInputModel()
    model.add_head("breed", "embedding", LinearHead(8, 3))
    model.add_head("age", "embedding", LinearHead(8, 5))

    cls_task = ClassificationTask(TargetInfo("breed", classes=("cat", "dog", "fox")))
    age_task = BinnedRegressionTask(TargetInfo("age", num_outputs=1, value_range=(0.0, 10.0)), num_bins=5)
    outputs = {
        "breed": resolve_task_export(cls_task)[1],
        "age": resolve_task_export(age_task)[1],
    }
    return DeployableModel(model, ["left", "right"], outputs)


def test_onnx_exporter_validates_constructor_options() -> None:
    invalid_cases: tuple[dict[str, Any], ...] = (
        {"opset": 0},
        {"opset": -1},
        {"opset": True},
        {"optimize": "yes"},
        {"external_data": 1},
        {"generic_names": "yes"},
    )
    for kwargs in invalid_cases:
        with pytest.raises(ConfigError):
            OnnxExporter(**kwargs)


def test_onnx_exporter_writes_named_dynamic_graph_and_fuses_batchnorm(tmp_path: Path) -> None:
    graph = _make_multitask_graph()
    example = (torch.randn(2, 4), torch.randn(2, 4))

    manifest = export_model(
        graph,
        example,
        {"onnx": OnnxExporter(opset=18, optimize=True)},
        tmp_path / "model",
    )
    onnx_path = tmp_path / "model.onnx"
    assert onnx_path.is_file()
    assert manifest.artifacts[0].metadata == {
        "opset": 18,
        "optimized": True,
        "input_names": ["left", "right"],
        "output_names": ["breed", "age"],
    }
    assert manifest.artifacts[0].parity is not None
    assert manifest.artifacts[0].parity.batches == (2, 1)

    proto = onnx.load(str(onnx_path))
    assert [inp.name for inp in proto.graph.input] == ["left", "right"]
    assert [out.name for out in proto.graph.output] == ["breed", "age"]
    for inp in proto.graph.input:
        dims = [dim.dim_param or dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        assert dims == ["batch", 4]
    op_types = {node.op_type for node in proto.graph.node}
    assert "BatchNormalization" not in op_types

    # Also verify serving an unseen batch size larger than the export batch size (batch=5).
    x5 = (torch.randn(5, 4), torch.randn(5, 4))
    graph.eval()
    with torch.no_grad():
        expected_x5 = tuple(graph(*x5))
    actual_x5 = OnnxExporter().load(onnx_path)(x5)
    for got, ref in zip(actual_x5, expected_x5, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-3)

    # Turning off optimization retains explicit BatchNormalization while still passing parity.
    unopt_manifest = export_model(
        graph,
        example,
        {"onnx": OnnxExporter(opset=18, optimize=False)},
        tmp_path / "unopt",
    )
    assert unopt_manifest.artifacts[0].metadata["optimized"] is False
    unopt_proto = onnx.load(str(tmp_path / "unopt.onnx"))
    assert "BatchNormalization" in {node.op_type for node in unopt_proto.graph.node}


def test_onnx_exporter_generic_names_for_single_and_multiple_tensors(tmp_path: Path) -> None:
    # Multi-input, multi-output -> input_0, input_1 and output_0, output_1
    multi_graph = _make_multitask_graph()
    multi_example = (torch.randn(2, 4), torch.randn(2, 4))
    multi_manifest = export_model(
        multi_graph,
        multi_example,
        {"onnx": OnnxExporter(opset=18, generic_names=True)},
        tmp_path / "multi",
    )
    assert multi_manifest.artifacts[0].metadata["input_names"] == ["input_0", "input_1"]
    assert multi_manifest.artifacts[0].metadata["output_names"] == ["output_0", "output_1"]

    # Single-input, single-output -> input and output
    single_model = _TinyConvModel()
    single_model.add_head("cls", "embedding", LinearHead(4, 2))
    single_graph = DeployableModel(single_model, ["image"], ["cls"])
    single_manifest = export_model(
        single_graph,
        (torch.randn(2, 3, 8, 8),),
        {"onnx": OnnxExporter(opset=18, generic_names=True)},
        tmp_path / "single",
    )
    assert single_manifest.artifacts[0].metadata["input_names"] == ["input"]
    assert single_manifest.artifacts[0].metadata["output_names"] == ["output"]


def test_onnx_exporter_tracks_and_cleans_external_data_sidecar(tmp_path: Path) -> None:
    graph = _make_multitask_graph()
    example = (torch.randn(2, 4), torch.randn(2, 4))

    ext_manifest = export_model(
        graph,
        example,
        {"onnx": OnnxExporter(external_data=True)},
        tmp_path / "model",
    )
    sidecar = tmp_path / "model.onnx.data"
    assert sidecar.is_file()
    assert ext_manifest.artifacts[0].sidecars == ("model.onnx.data",)

    # Reload the published external-data artifact after staging replacement.
    graph.eval()
    with torch.no_grad():
        expected = tuple(graph(*example))
    actual = OnnxExporter().load(tmp_path / "model.onnx")(example)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-3)

    # Re-exporting without external_data removes the stale sidecar so manifest cannot misreport it.
    inline_manifest = export_model(
        graph,
        example,
        {"onnx": OnnxExporter(external_data=False)},
        tmp_path / "model",
    )
    assert not sidecar.exists()
    assert inline_manifest.artifacts[0].sidecars == ()


def test_onnx_exporter_rejects_silently_substituted_opset(tmp_path: Path) -> None:
    model = _TwoInputModel()
    model.add_head("cls", "embedding", LinearHead(8, 2))
    graph = DeployableModel(model, ["left", "right"], ["cls"])
    example = (torch.randn(2, 4), torch.randn(2, 4))

    # First export a valid external-data bundle; a failed opset retry must leave it intact.
    export_model(graph, example, {"onnx": OnnxExporter(external_data=True)}, tmp_path / "model")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert {"model.onnx", "model.onnx.data", "model.json"} <= before.keys()

    with pytest.raises(ExportError, match="requested opset 99"):
        export_model(graph, example, {"onnx": OnnxExporter(opset=99)}, tmp_path / "model")
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_pipeline_train_and_reexport_with_registered_onnx_backend(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.MODELS).register("tiny_conv")(_TinyConvModel)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for idx in range(8):
        img_path = img_dir / f"{idx}.png"
        Image.fromarray(np.full((16, 16, 3), (idx * 30) % 255, dtype=np.uint8)).save(img_path)
        rows.append({"image_path": str(img_path), "label": "cat" if idx % 2 == 0 else "dog", "age": float(idx)})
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
        "run": {"name": "onnx-e2e", "seed": 42, "output_dir": str(tmp_path / "run")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.0, "seed": 42},
            "inputs": {"image": {"_target_": "image", "column": "image_path"}},
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "transforms": {"train": pipeline, "val": pipeline},
        "model": {"_target_": "tiny_conv"},
        "tasks": {
            "species": {
                "_target_": "binary_classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            },
            "age": {
                "_target_": "binned_regression",
                "num_bins": 5,
                "target_encoder": {"_target_": "continuous", "column": "age", "value_range": [0.0, 10.0]},
            },
        },
        "training": {
            "optimizer": {"_target_": "AdamW", "lr": 1e-2},
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
        },
        "callbacks": {
            "checkpoint": {
                "_target_": "ModelCheckpoint",
                "dirpath": str(tmp_path / "run" / "checkpoints"),
                "filename": "best",
                "monitor": "val/loss",
                "mode": "min",
                "save_weights_only": True,
            }
        },
        "export": {"onnx": {"_target_": "onnx", "opset": 18}},
    }

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert result.best_checkpoint is not None
    assert result.exported["onnx"] == tmp_path / "run" / "export" / "model.onnx"
    assert result.exported["onnx"].is_file()

    # Standalone re-export switching species -> raw logits and age -> per-bin softmax.
    payload["tasks"]["species"]["export"] = "raw"
    payload["tasks"]["age"]["export"] = "softmax"
    reexported = export_checkpoint(
        ExperimentConfig.model_validate(payload),
        checkpoint=result.best_checkpoint,
        output_dir=tmp_path / "raw_export",
        catalog=catalog,
    )
    assert [out.mode for out in reexported.outputs] == ["raw", "softmax"]
    saved = json.loads((tmp_path / "raw_export" / "model.json").read_text(encoding="utf-8"))
    assert saved["outputs"][1]["metadata"]["bin_centers"] == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert saved["outputs"][1]["dtype"] == "float32"


def test_onnx_exporter_wraps_corrupt_file_in_export_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_text("not-an-onnx-model", encoding="utf-8")
    exporter = OnnxExporter()
    with pytest.raises(ExportError, match="Failed to load ONNX model"):
        exporter.load(corrupt)
    with pytest.raises(ExportError, match="Failed to inspect ONNX model"):
        exporter.metadata(corrupt)
