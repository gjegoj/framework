"""Unit tests for the core export scaffold: DeployableModel, Exporter, verification, and manifest."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, ExportError, Layout, TensorInfo
from mlfw.export import (
    DeployableModel,
    Exporter,
    ExportManifest,
    MnnExporter,
    OnnxExporter,
    Pt2Exporter,
    Runnable,
    as_outputs,
    export_model,
    verify_artifact,
)
from mlfw.export.base import validate_example_batch
from mlfw.export.manifest import _format_json
from mlfw.models import ImageModel, LinearHead, Model


class _DummyModel(Model):
    def __init__(self, features: int = 4) -> None:
        super().__init__()
        self._features = features
        self.net = nn.Sequential(nn.Linear(features, features), nn.BatchNorm1d(features))

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, self._features)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": self.net(inputs["x"])}


class _DummyImageModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=1)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.conv(images).mean(dim=(-2, -1))}


class _MemoryExporter(Exporter):
    """Lightweight in-process Exporter for testing scaffold contracts without third-party runtimes."""

    suffix: ClassVar[str] = "mock"

    def __init__(
        self,
        *,
        drift: float = 0.0,
        wrong_shape: bool = False,
        wrong_dtype: bool = False,
        runtime_error: bool = False,
        drop_output: bool = False,
        emit_nan: bool = False,
        flip_rows: bool = False,
        write_sidecar: bool = False,
        atol: float | None = None,
        rtol: float | None = None,
        verify: bool = True,
    ) -> None:
        super().__init__(atol=atol, rtol=rtol, verify=verify)
        self.drift = drift
        self.wrong_shape = wrong_shape
        self.wrong_dtype = wrong_dtype
        self.runtime_error = runtime_error
        self.drop_output = drop_output
        self.emit_nan = emit_nan
        self.flip_rows = flip_rows
        self.write_sidecar = write_sidecar
        self._graph: DeployableModel | None = None

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        del example
        self._graph = graph
        path.write_text("mock-artifact", encoding="utf-8")
        if self.write_sidecar:
            Path(f"{path}.data").write_text("mock-weights", encoding="utf-8")

    def sidecar_files(self, path: Path) -> tuple[Path, ...]:
        sidecar = Path(f"{path}.data")
        return (sidecar,) if sidecar.exists() else ()

    def metadata(self, path: Path) -> dict[str, Any]:
        del path
        return {"format": "mock"}

    def load(self, path: Path) -> Runnable:
        del path
        assert self._graph is not None
        graph = self._graph

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            if self.runtime_error:
                raise RuntimeError("backend boom")
            with torch.no_grad():
                outputs = as_outputs(graph(*tensors))
            if self.drop_output:
                return outputs[:-1]
            if self.wrong_shape:
                return tuple(out[:, :1] if out.ndim >= 2 and out.shape[1] > 1 else out.unsqueeze(-1) for out in outputs)
            if self.wrong_dtype:
                outputs = tuple(out.to(torch.int64) for out in outputs)
            elif self.emit_nan:
                bad = outputs[0].clone()
                bad.reshape(-1)[0] = float("nan")
                outputs = (bad, *outputs[1:])
            elif self.drift:
                outputs = tuple(out + self.drift for out in outputs)
            elif self.flip_rows:
                outputs = tuple(out.flip(0) for out in outputs)
            return outputs

        return run


class _DuplicateSuffixExporter(_MemoryExporter):
    suffix: ClassVar[str] = "mock"


class _Softmax(nn.Module):
    def forward(self, tensor: Tensor) -> Tensor:
        return tensor.softmax(dim=1)


class _Scale(nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, tensor: Tensor) -> Tensor:
        return tensor * self.factor


class _Normalize(nn.Module):
    def forward(self, tensor: Tensor) -> Tensor:
        return torch.nn.functional.normalize(tensor, dim=1)


def _make_two_head_model() -> _DummyModel:
    model = _DummyModel(4)
    model.add_head("cls", "embedding", LinearHead(4, 3))
    model.add_head("reg", "embedding", LinearHead(4, 1))
    return model


def test_deployable_model_single_and_multi_output_postprocessors() -> None:
    model = _make_two_head_model()

    single = DeployableModel(model, ["x"], {"cls": _Softmax()})
    x = torch.randn(2, 4)
    out = single(x)
    assert isinstance(out, Tensor)
    assert out.shape == (2, 3)
    torch.testing.assert_close(out.sum(dim=1), torch.ones(2))
    assert as_outputs(out) == (out,)

    multi = DeployableModel(model, ["x"], {"cls": None, "reg": _Scale(2.0)})
    cls_out, reg_out = multi(x)
    assert cls_out.shape == (2, 3)
    assert reg_out.shape == (2, 1)


def test_deployable_model_skips_unexported_heads_and_traces_only_selected(tmp_path: Path) -> None:
    calls: list[str] = []

    class _CountingHead(LinearHead):
        def __init__(self, label: str, in_features: int, out_features: int) -> None:
            super().__init__(in_features, out_features)
            self._label = label

        def forward(self, inputs: Tensor) -> Tensor:
            calls.append(self._label)
            return super().forward(inputs)

    model = _DummyModel(4).eval()
    model.add_head("keep", "embedding", _CountingHead("keep", 4, 3))
    model.add_head("drop", "embedding", _CountingHead("drop", 4, 5))

    graph = DeployableModel(model, ["x"], ["keep"])
    example = torch.randn(2, 4)
    out = graph(example)
    assert isinstance(out, Tensor) and out.shape == (2, 3)
    assert calls == ["keep"]

    pt2_program = torch.export.export(graph, (example,))
    used_params = {node.name for node in pt2_program.graph.nodes if node.op == "placeholder" and node.users}
    assert any("heads_keep" in name for name in used_params)
    assert not any("heads_drop" in name for name in used_params)

    pt2_path = tmp_path / "keep.pt2"
    torch.export.save(pt2_program, pt2_path)
    reloaded = torch.export.load(pt2_path)
    reloaded_out = reloaded.module()(example)
    torch.testing.assert_close(reloaded_out, out)


def test_deployable_model_validation_errors() -> None:
    model = _make_two_head_model()
    with pytest.raises(ConfigError, match="unique input name"):
        DeployableModel(model, [], ["cls"])
    with pytest.raises(ConfigError, match="unique input name"):
        DeployableModel(model, ["x", "x"], ["cls"])
    with pytest.raises(ConfigError, match="at least one output"):
        DeployableModel(model, ["x"], [])
    with pytest.raises(ConfigError, match="duplicate output"):
        DeployableModel(model, ["x"], ["cls", "cls"])
    with pytest.raises(ConfigError, match=r"not in model\.heads"):
        DeployableModel(model, ["x"], ["missing"])
    with pytest.raises(ConfigError, match=r"must be an nn\.Module or None"):
        DeployableModel(model, ["x"], {"cls": lambda t: t})  # type: ignore[dict-item]

    graph = DeployableModel(model, ["x"], ["cls"])
    with pytest.raises(ExportError, match="expects 1 input"):
        graph(torch.randn(2, 4), torch.randn(2, 4))

    image_model = _DummyImageModel()
    image_model.add_head("cls", "embedding", LinearHead(4, 2))
    with pytest.raises(ConfigError, match="exactly 1 input name for ImageModel"):
        DeployableModel(image_model, ["left", "right"], ["cls"])


def test_exporter_validates_tolerances_and_example_batch(tmp_path: Path) -> None:
    for kwargs in (
        {"atol": -1.0},
        {"rtol": float("nan")},
        {"atol": float("inf")},
        {"atol": 0.0, "rtol": 0.0},
        {"verify": False, "atol": 1e-2},
        {"verify": False, "atol": 1e-4},
    ):
        with pytest.raises(ConfigError):
            _MemoryExporter(**kwargs)  # type: ignore[arg-type]

    for cls in (OnnxExporter, MnnExporter):
        with pytest.raises(ConfigError):
            cls(verify=False, atol=1e-4)

    for bad_suffix in ("", ".bad", "a/b", "has space"):
        with pytest.raises(ConfigError, match="valid file suffix"):
            type("_BadSuffix", (_MemoryExporter,), {"suffix": bad_suffix})

    with pytest.raises(ConfigError, match="reserved manifest suffix"):
        type("_JsonSuffix", (_MemoryExporter,), {"suffix": "json"})

    class _MissingSuffix(Exporter):
        def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
            del graph, example, path

        def load(self, path: Path) -> Runnable:
            del path
            raise AssertionError

    with pytest.raises(ConfigError, match="valid file suffix"):
        _MissingSuffix()

    with pytest.raises(ExportError, match="share one batch size"):
        validate_example_batch((torch.randn(2, 4), torch.randn(3, 4)), ("a", "b"))

    exporter = _MemoryExporter()
    assert exporter.artifact_path(Path("out/model.v2")) == Path("out/model.v2.mock")

    graph = DeployableModel(_make_two_head_model(), ["x"], ["cls"])
    with pytest.raises(ExportError, match="at least 2 rows"):
        export_model(graph, (torch.randn(1, 4),), {"mock": exporter}, tmp_path / "model")
    assert not any(tmp_path.iterdir())


def _write(exporter: Exporter, graph: DeployableModel, example: tuple[Tensor, ...], stem: Path) -> Path:
    path = exporter.artifact_path(stem)
    exporter.write(graph, example, path)
    return path


def test_verify_artifact_catches_drift_shape_mismatch_and_nans(tmp_path: Path) -> None:
    model = _make_two_head_model().eval()
    graph = DeployableModel(model, ["x"], ["cls", "reg"])
    example = (torch.randn(2, 4),)

    ok_exporter = _MemoryExporter(drift=1e-6)
    path = _write(ok_exporter, graph, example, tmp_path / "ok")
    parity = verify_artifact(ok_exporter, path, graph, example)
    assert parity.within_tolerance
    assert parity.batches == (2, 1)
    assert parity.max_diff == pytest.approx(1e-6, rel=1e-2)

    bad_drift = _MemoryExporter(drift=1e-2, atol=1e-4, rtol=1e-3)
    path = _write(bad_drift, graph, example, tmp_path / "drift")
    with pytest.raises(ExportError, match=r"Verification failed for 'drift\.mock' output '(cls|reg)'"):
        verify_artifact(bad_drift, path, graph, example)

    bad_shape = _MemoryExporter(wrong_shape=True)
    path = _write(bad_shape, graph, example, tmp_path / "shape")
    with pytest.raises(ExportError, match="has shape"):
        verify_artifact(bad_shape, path, graph, example)

    bad_count = _MemoryExporter(drop_output=True)
    path = _write(bad_count, graph, example, tmp_path / "count")
    with pytest.raises(ExportError, match="returned 1 output"):
        verify_artifact(bad_count, path, graph, example)

    bad_nan = _MemoryExporter(emit_nan=True)
    path = _write(bad_nan, graph, example, tmp_path / "nan")
    with pytest.raises(ExportError, match="non-finite"):
        verify_artifact(bad_nan, path, graph, example)

    bad_dtype = _MemoryExporter(wrong_dtype=True)
    path = _write(bad_dtype, graph, example, tmp_path / "dtype")
    with pytest.raises(ExportError, match=r"has dtype torch\.int64"):
        verify_artifact(bad_dtype, path, graph, example)

    bad_run = _MemoryExporter(runtime_error=True)
    path = _write(bad_run, graph, example, tmp_path / "run_err")
    with pytest.raises(ExportError, match=r"Failed to run.*backend boom"):
        verify_artifact(bad_run, path, graph, example)

    # Empty (0-element) output tensors must not crash argmax.
    class _EmptyModel(Model):
        @property
        def feature_info(self) -> Mapping[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {"pooled": inputs["x"][:, :0]}

    empty_model = _EmptyModel().eval()
    empty_model.add_head("empty", "embedding", nn.Identity())  # type: ignore[arg-type]
    empty_graph = DeployableModel(empty_model, ["x"], ["empty"])
    empty_path = _write(ok_exporter, empty_graph, example, tmp_path / "empty")
    assert verify_artifact(ok_exporter, empty_path, empty_graph, example).within_tolerance

    # Non-finite values from the source model itself must also fail rather than matching NaN==NaN.
    nan_example = (torch.full((2, 4), float("nan")),)
    path = _write(ok_exporter, graph, nan_example, tmp_path / "src_nan")
    with pytest.raises(ExportError, match="non-finite"):
        verify_artifact(ok_exporter, path, graph, nan_example)


def test_verify_artifact_detects_reordered_batch_rows(tmp_path: Path) -> None:
    graph = DeployableModel(_make_two_head_model().eval(), ["x"], ["cls"])
    exporter = _MemoryExporter(flip_rows=True)
    distinct = (torch.tensor([[1.0, 2.0, 3.0, 4.0], [-4.0, 3.0, -2.0, 1.0]]),)
    path = _write(exporter, graph, distinct, tmp_path / "flip")
    with pytest.raises(ExportError, match="Verification failed"):
        verify_artifact(exporter, path, graph, distinct)


def test_export_model_rejects_unknown_output_manifest_keys(tmp_path: Path) -> None:
    graph = DeployableModel(_make_two_head_model().eval(), ["x"], ["cls"])
    example = (torch.randn(2, 4),)
    with pytest.raises(ConfigError, match="output_modes contains unknown key"):
        export_model(graph, example, {"mock": _MemoryExporter()}, tmp_path / "m", output_modes={"missing": "raw"})
    with pytest.raises(ConfigError, match="output_metadata contains unknown key"):
        export_model(
            graph,
            example,
            {"mock": _MemoryExporter()},
            tmp_path / "m",
            output_metadata={"missing": {"semantics": "x"}},
        )
    with pytest.raises(ConfigError, match="input_normalization contains unknown key"):
        export_model(
            graph,
            example,
            {"mock": _MemoryExporter()},
            tmp_path / "m",
            input_normalization={"missing": {"mean": [0.0], "std": [1.0]}},
        )


def test_export_model_writes_manifest_restores_modes_and_handles_views(tmp_path: Path) -> None:
    model = _DummyImageModel()
    model.add_head("emb", "embedding", LinearHead(4, 8))
    model.views = 2
    model.train()
    model.conv.eval()  # mixed submodule training/eval mode (as with Freeze)

    graph = DeployableModel(model, ["image"], {"emb": _Normalize()})
    example = (torch.randn(2, 3, 8, 8),)
    exporter = _MemoryExporter(write_sidecar=True)

    manifest = export_model(
        graph,
        example,
        {"mock": exporter},
        tmp_path / "model",
        output_modes={"emb": "normalize"},
        output_metadata={"emb": {"semantics": "embedding"}},
    )
    assert model.training is True
    assert model.conv.training is False
    assert model.views == 2

    manifest_path = tmp_path / "model.json"
    assert manifest_path.is_file()
    raw_text = manifest_path.read_text(encoding="utf-8")
    assert '"shape": [3, 8, 8]' in raw_text
    assert '"batches": [2, 1]' in raw_text
    saved = json.loads(raw_text)
    assert saved["inputs"] == [{"name": "image", "shape": [3, 8, 8], "dtype": "float32"}]
    assert saved["outputs"] == [
        {
            "name": "emb",
            "mode": "normalize",
            "shape": [8],
            "dtype": "float32",
            "metadata": {"semantics": "embedding"},
        }
    ]
    assert saved["artifacts"][0]["file"] == "model.mock"
    assert saved["artifacts"][0]["sidecars"] == ["model.mock.data"]
    assert saved["artifacts"][0]["metadata"] == {"format": "mock"}
    assert saved["artifacts"][0]["parity"]["batches"] == [2, 1]
    assert saved["artifacts"][0]["parity"]["atol"] == 1e-4
    assert saved["artifacts"][0]["parity"]["rtol"] == 1e-3
    assert ExportManifest.load(manifest_path) == manifest
    assert len(manifest.artifacts) == 1

    # Duplicate suffix must be rejected before writing.
    with pytest.raises(ConfigError, match=r"\.mock"):
        export_model(graph, example, {"a": _MemoryExporter(), "b": _DuplicateSuffixExporter()}, tmp_path / "dup")

    # A failed re-export keeps the previous verified bundle intact and leaves no staging directory behind.
    previous = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ExportError):
        export_model(graph, example, {"mock": _MemoryExporter(drift=1.0)}, tmp_path / "model")
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous

    # A successful inline re-export replaces the artifact and removes the stale sidecar.
    export_model(graph, example, {"mock": _MemoryExporter()}, tmp_path / "model")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.json", "model.mock"]

    # Grouped ImageModel exports as single-image without mutating model.inputs or model.views.
    grouped_model = _DummyImageModel()
    grouped_model.add_head("emb", "embedding", LinearHead(4, 8))
    grouped_model.inputs = ("anchor", "positive")
    grouped_model.views = 1
    grouped_graph = DeployableModel(grouped_model, ["image"], {"emb": _Normalize()})
    grouped_manifest = export_model(grouped_graph, example, {"mock": _MemoryExporter()}, tmp_path / "grouped")
    assert grouped_model.inputs == ("anchor", "positive")
    assert grouped_model.views == 1
    assert [inp.name for inp in grouped_manifest.inputs] == ["image"]
    assert grouped_manifest.outputs[0].shape == (8,)


def test_export_manifest_round_trips_unverified_and_rejects_nan(tmp_path: Path) -> None:
    graph = DeployableModel(_make_two_head_model().eval(), ["x"], ["cls"])
    example = (torch.randn(2, 4),)
    unverified_manifest = export_model(
        graph,
        example,
        {"mock": _MemoryExporter(verify=False)},
        tmp_path / "unverified",
    )
    assert unverified_manifest.artifacts[0].parity is None
    assert ExportManifest.load(tmp_path / "unverified.json") == unverified_manifest

    with pytest.raises(ValueError, match="Out of range float"):
        _format_json({"bad": float("nan")})

    # to_dict() emits JSON-native lists (not tuples) and load() wraps invalid files in ExportError.
    verified_manifest = export_model(graph, example, {"mock": _MemoryExporter(write_sidecar=True)}, tmp_path / "list")
    dumped = verified_manifest.to_dict()
    assert isinstance(dumped["artifacts"][0]["sidecars"], list)
    assert isinstance(dumped["artifacts"][0]["parity"]["batches"], list)

    corrupt_manifest = tmp_path / "corrupt.json"
    corrupt_manifest.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ExportError, match="Failed to load export manifest"):
        ExportManifest.load(corrupt_manifest)


def test_verify_artifact_checks_float64_large_int64_and_empty_batches(tmp_path: Path) -> None:
    class _FixedOutputModel(Model):
        def __init__(self, dtype: torch.dtype, offset: float | int) -> None:
            super().__init__()
            self._dtype = dtype
            self._offset = offset

        @property
        def feature_info(self) -> Mapping[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 2)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {"pooled": inputs["x"].to(self._dtype) + self._offset}

    class _CustomOutputExporter(Exporter):
        suffix: ClassVar[str] = "custom"

        def __init__(
            self,
            output_fn: Any,
            *,
            atol: float = 1e-10,
            rtol: float = 1e-10,
            batches: tuple[int, ...] = (2, 1),
        ) -> None:
            super().__init__(atol=atol, rtol=rtol)
            self._output_fn = output_fn
            self._batches = batches

        def verify_batches(self, written_batch: int) -> tuple[int, ...]:
            del written_batch
            return self._batches

        def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
            del graph, example
            path.write_text("ok", encoding="utf-8")

        def load(self, path: Path) -> Runnable:
            del path
            return lambda tensors: (self._output_fn(tensors[0]),)

    f64_model = _FixedOutputModel(torch.float64, 1.0).eval()
    f64_model.add_head("y", "embedding", nn.Identity())  # type: ignore[arg-type]
    f64_graph = DeployableModel(f64_model, ["x"], ["y"])
    f64_example = (torch.zeros(2, 2, dtype=torch.float64),)
    f64_exp = _CustomOutputExporter(lambda t: t + 1.0 + 1e-8)
    f64_path = _write(f64_exp, f64_graph, f64_example, tmp_path / "f64")
    with pytest.raises(ExportError, match="Verification failed"):
        verify_artifact(f64_exp, f64_path, f64_graph, f64_example)

    i64_model = _FixedOutputModel(torch.int64, 2**25).eval()
    i64_model.add_head("y", "embedding", nn.Identity())  # type: ignore[arg-type]
    i64_graph = DeployableModel(i64_model, ["x"], ["y"])
    i64_example = (torch.zeros(2, 2, dtype=torch.int64),)
    i64_exp = _CustomOutputExporter(lambda t: t + 2**25 + 1, atol=1e-4, rtol=1e-3)
    i64_path = _write(i64_exp, i64_graph, i64_example, tmp_path / "i64")
    with pytest.raises(ExportError, match="Verification failed"):
        verify_artifact(i64_exp, i64_path, i64_graph, i64_example)

    i64_ok = _CustomOutputExporter(lambda t: t + 2**25, atol=1e-4, rtol=1e-3)
    assert verify_artifact(i64_ok, i64_path, i64_graph, i64_example).within_tolerance

    bool_model = _FixedOutputModel(torch.bool, False).eval()
    bool_model.add_head("y", "embedding", nn.Identity())  # type: ignore[arg-type]
    bool_graph = DeployableModel(bool_model, ["x"], ["y"])
    bool_example = (torch.zeros(2, 2, dtype=torch.bool),)
    bool_ok = _CustomOutputExporter(lambda t: t, atol=2.0)
    bool_path = _write(bool_ok, bool_graph, bool_example, tmp_path / "bool")
    assert verify_artifact(bool_ok, bool_path, bool_graph, bool_example).within_tolerance
    bool_exp = _CustomOutputExporter(torch.logical_not, atol=2.0)
    with pytest.raises(ExportError, match="Verification failed"):
        verify_artifact(bool_exp, bool_path, bool_graph, bool_example)

    empty_batches_exp = _CustomOutputExporter(lambda t: t, batches=())
    empty_path = _write(empty_batches_exp, f64_graph, f64_example, tmp_path / "eb")
    with pytest.raises(ExportError, match="verify_batches"):
        verify_artifact(empty_batches_exp, empty_path, f64_graph, f64_example)


def test_export_model_disables_active_cpu_autocast(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    model = _DummyImageModel().eval()
    model.add_head("cls", "embedding", LinearHead(4, 3))
    graph = DeployableModel(model, ["image"], ["cls"])
    example = (torch.randn(2, 3, 8, 8),)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        manifest = export_model(
            graph,
            example,
            {"onnx": OnnxExporter(opset=18), "pt2": Pt2Exporter()},
            tmp_path / "autocast",
        )
    assert manifest.outputs[0].dtype == "float32"
    assert len(manifest.artifacts) == 2


@pytest.mark.parametrize(
    ("missing_module", "extra", "invoke"),
    [
        ("onnx", "mlfw[onnx]", lambda p: OnnxExporter().write(None, (), p)),  # type: ignore[arg-type]
        ("onnxscript", "mlfw[onnx]", lambda p: OnnxExporter().write(None, (), p)),  # type: ignore[arg-type]
        ("onnxruntime", "mlfw[onnx]", lambda p: OnnxExporter().load(p)),
        ("MNN", "mlfw[mnn]", lambda p: MnnExporter().write(None, (), p)),  # type: ignore[arg-type]
    ],
)
def test_missing_optional_export_dependency_reports_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_module: str,
    extra: str,
    invoke: Any,
) -> None:
    monkeypatch.setitem(sys.modules, missing_module, None)
    with pytest.raises(ConfigError) as exc_info:
        invoke(tmp_path / "model.bin")
    assert extra in str(exc_info.value)
