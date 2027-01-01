"""Configuration and CUDA parity tests for TensorRT engines."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from mlfw.config import load_config
from mlfw.core import ComponentCatalog, ConfigError, ExportError, Layout, TargetInfo, TensorInfo
from mlfw.export import DeployableModel, ExportManifest, OnnxExporter, TensorRtExporter, export_model, export_registry
from mlfw.models import ImageModel, LinearHead, Model
from mlfw.pipeline import load_builtin_packages
from mlfw.pipeline.export import build_exporters, resolve_task_export, validate_exports
from mlfw.tasks import BinnedRegressionTask, ClassificationTask


def test_tensorrt_config_needs_no_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    catalog = load_builtin_packages(ComponentCatalog())
    config = load_config(
        "configs/classification.yaml", ["export.gpu={_target_: tensorrt, precision: fp16, max_batch: 4}"]
    )
    validate_exports(config, catalog)
    exporter = build_exporters(config, catalog)["gpu"]
    assert export_registry.get("tensorrt") is type(exporter)
    assert exporter.artifact_path(tmp_path / "model") == tmp_path / "model.engine"
    assert exporter.verify_batches(2) == (1, 4)
    assert (exporter.atol, exporter.rtol) == (1e-2, 1e-2)
    with pytest.raises(ConfigError, match=r"mlfw\[tensorrt\]"):
        exporter.load(tmp_path / "model.engine")


@pytest.mark.parametrize(
    "options",
    [
        {"precision": "bf16"},
        {"precision": 16},
        {"min_batch": True},
        {"opt_batch": True},
        {"max_batch": True},
        {"min_batch": 1.0},
        {"opt_batch": 1.0},
        {"max_batch": 2.5},
        {"min_batch": 0},
        {"min_batch": 2, "max_batch": 3},
        {"opt_batch": 3, "max_batch": 2},
        {"workspace_mb": True},
        {"workspace_mb": 0},
        {"workspace_mb": -1},
        {"workspace_mb": 1.5},
        {"opset": False},
        {"opset": 0},
        {"generic_names": 1},
        {"verify": 1},
        {"verify": False, "atol": 0.1},
        {"verify": False, "rtol": 0.1},
        {"atol": -1},
        {"rtol": float("nan")},
    ],
)
def test_invalid_options_raise_config_error(options: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        TensorRtExporter(**options)


def test_verification_uses_only_distinct_profile_batches() -> None:
    fixed = TensorRtExporter()
    assert fixed.verify_batches(2) == (1,)
    assert (fixed.atol, fixed.rtol) == (1e-4, 1e-3)
    dynamic = TensorRtExporter(min_batch=3, opt_batch=5, max_batch=8, precision="fp16", atol=0.005)
    assert dynamic.verify_batches(2) == (3, 5, 8)
    assert (dynamic.atol, dynamic.rtol) == (0.005, 0.01)


def test_missing_cuda_reports_device_requirement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ConfigError, match="CUDA"):
        TensorRtExporter().load(tmp_path / "model.engine")


def test_runtime_preflight_checks_cuda_and_fp16_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ConfigError, match="CUDA"):
        TensorRtExporter().check_runtime()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("onnx", "onnxscript"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    TensorRtExporter().check_runtime()
    with pytest.raises(ConfigError, match="FP16 conversion"):
        TensorRtExporter(precision="fp16", verify=False).check_runtime()


class _ConvModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())

    @property
    def feature_info(self) -> Mapping[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.stem(images).mean(dim=(-2, -1))}


class _TwoInputModel(Model):
    @property
    def feature_info(self) -> Mapping[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": inputs["z_in"] - inputs["a_in"]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TensorRT requires CUDA")
class TestTensorRtEngine:
    @pytest.fixture(autouse=True)
    def require_tensorrt(self) -> None:
        pytest.importorskip("tensorrt")

    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    def test_dynamic_conv_parity_and_reload(self, tmp_path: Path, precision: str) -> None:
        model = _ConvModel()
        model.add_head("label", "embedding", LinearHead(8, 3))
        graph = DeployableModel(model, ["image"], ["label"]).eval()
        example = (torch.randn(2, 3, 16, 16),)
        exporter = TensorRtExporter(precision=precision, opt_batch=2, max_batch=4, workspace_mb=256)
        manifest = export_model(graph, example, {"tensorrt": exporter}, tmp_path / "model")
        record = manifest.artifacts[0]
        assert record.parity is not None and record.parity.batches == (1, 2, 4)
        assert record.parity.within_tolerance
        assert record.metadata["batch"] == {"min": 1, "opt": 2, "max": 4}
        assert record.metadata["precision"] == precision
        assert record.metadata["device_name"] == torch.cuda.get_device_name()
        assert record.metadata["tensorrt_version"] == sys.modules["tensorrt"].__version__
        assert {file.name for file in tmp_path.iterdir()} == {"model.engine", "model.json"}
        run = TensorRtExporter().load(tmp_path / "model.engine")
        unseen = torch.randn(3, 3, 16, 16)
        (actual,) = run((unseen,))
        torch.testing.assert_close(actual, graph(unseen), atol=exporter.atol, rtol=exporter.rtol)
        with pytest.raises(ExportError, match="image"):
            run((unseen.double(),))
        with pytest.raises(ExportError, match="image"):
            run((unseen.repeat(2, 1, 1, 1),))

    def test_fp16_rounds_inside_engine_and_preserves_io_types(self, tmp_path: Path) -> None:
        model = _TwoInputModel()
        head = LinearHead(4, 4, bias=False)
        with torch.no_grad():
            head.fc.weight.copy_(torch.eye(4))
        model.add_head("score", "embedding", head)
        graph = DeployableModel(model, ["z_in", "a_in"], ["score"]).eval()
        values = torch.tensor([[1.234567, 3.141592, 0.1, 0.2]]).repeat(2, 1)
        example = (values, torch.zeros_like(values))
        path = tmp_path / "half.engine"
        TensorRtExporter(precision="fp16", max_batch=2).write(graph, example, path)
        reader = TensorRtExporter()
        run = reader.load(path)
        (actual,) = run((values[:1], torch.zeros_like(values[:1])))
        torch.testing.assert_close(actual, values[:1].half().float(), rtol=0, atol=0)
        assert reader.metadata(path)["precision"] == "fp16"
        with pytest.raises(ExportError, match="expected inputs"):
            run((values[:1],))
        with pytest.raises(ExportError, match="batch"):
            run((values[:1], values))

    @pytest.mark.parametrize("generic", [False, True])
    def test_joint_export_preserves_postprocessors_and_order(self, tmp_path: Path, generic: bool) -> None:
        model = _TwoInputModel()
        model.add_head("z_breed", "embedding", LinearHead(4, 3))
        model.add_head("a_age", "embedding", LinearHead(4, 5))
        breed = ClassificationTask(TargetInfo("z_breed", classes=("cat", "dog", "fox")))
        age = BinnedRegressionTask(TargetInfo("a_age", num_outputs=1, value_range=(0.0, 10.0)), num_bins=5)
        outputs = {
            "z_breed": resolve_task_export(breed, "softmax")[1],
            "a_age": resolve_task_export(age, "expected")[1],
        }
        graph = DeployableModel(model, ["z_in", "a_in"], outputs)
        exporters = {
            "onnx": OnnxExporter(external_data=True),
            "tensorrt": TensorRtExporter(generic_names=generic, opset=18),
        }
        example = (torch.randn(2, 4), torch.randn(2, 4))
        manifest = export_model(graph, example, exporters, tmp_path / "model")
        assert ExportManifest.load(tmp_path / "model.json") == manifest
        assert (tmp_path / "model.engine").is_file()
        assert (tmp_path / "model.onnx.data").is_file()
        onnx, engine = manifest.artifacts
        assert onnx.metadata["input_names"] == ["z_in", "a_in"]
        assert engine.metadata["input_names"] == (["input_0", "input_1"] if generic else ["z_in", "a_in"])
        assert engine.metadata["output_names"] == (["output_0", "output_1"] if generic else ["z_breed", "a_age"])
        assert engine.parity is not None and engine.parity.batches == (1,)
        assert engine.parity.within_tolerance

    @pytest.mark.parametrize("content", [b"", b"corrupt engine"])
    def test_unreadable_engine(self, tmp_path: Path, content: bytes) -> None:
        path = tmp_path / "broken.engine"
        path.write_bytes(content)
        with pytest.raises(ExportError, match=r"broken\.engine"):
            TensorRtExporter().load(path)
