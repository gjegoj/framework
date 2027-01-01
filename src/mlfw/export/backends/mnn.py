"""Alibaba MNN export backend (`.mnn`) converted from ONNX and verified in the MNN runtime."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

import numpy as np
import torch
from torch import Tensor

from mlfw.core import ConfigError, ExportError
from mlfw.export.backends.onnx import OnnxExporter
from mlfw.export.base import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE, Exporter, Runnable
from mlfw.export.deployable import DeployableModel
from mlfw.export.registry import export_registry

FP16_ABSOLUTE_TOLERANCE = 1e-2
FP16_RELATIVE_TOLERANCE = 1e-2

# Run mnnconvert in a subprocess to isolate native C++ stdout chatter and hard process exits.
_CONVERTER_SNIPPET = (
    "import sys, _tools; ok = _tools.mnnconvert(['mnnconvert', *sys.argv[1:]]); sys.exit(0 if ok else 1)"
)


def _require_mnn() -> Any:
    try:
        import MNN
    except ImportError as exc:
        raise ConfigError(
            "Install the 'mnn' extra (e.g. `uv sync --extra mnn` or `pip install 'mlfw[mnn]'`) "
            "to enable MNN model export."
        ) from exc
    return MNN


def _file_key(path: Path) -> tuple[Path, int, int]:
    stat = path.stat()
    return (path.resolve(), stat.st_mtime_ns, stat.st_size)


@export_registry.register("mnn")
class MnnExporter(Exporter):
    """Export a ``DeployableModel`` to ``.mnn`` via ONNX and verify parity in the MNN CPU runtime.

    Args:
        fp16 (bool): Store convolution and linear weights in FP16 (halving file size). Defaults to ``False``.
        opset (int | None): Optional ONNX operator set used for intermediate conversion. Defaults to ``None``.
        generic_names (bool): Name tensors ``input``/``output`` (or ``input_0``/``output_0`` when multiple)
            instead of YAML domain names. Defaults to ``False``.
        atol (float | None): Absolute verification tolerance (defaults to ``1e-4`` for FP32, ``1e-2`` for FP16).
        rtol (float | None): Relative verification tolerance (defaults to ``1e-3`` for FP32, ``1e-2`` for FP16).
        verify (bool): Verify the written ``.mnn`` file in the MNN runtime across batch sizes. Defaults to ``True``.
    """

    suffix: ClassVar[str] = "mnn"

    def __init__(
        self,
        *,
        fp16: bool = False,
        opset: int | None = None,
        generic_names: bool = False,
        atol: float | None = None,
        rtol: float | None = None,
        verify: bool = True,
    ) -> None:
        if not isinstance(fp16, bool):
            raise ConfigError(f"MnnExporter 'fp16' must be a bool, got {fp16!r}.")
        self.fp16 = fp16
        super().__init__(atol=atol, rtol=rtol, verify=verify)
        self._onnx = OnnxExporter(opset=opset, generic_names=generic_names, verify=False)
        self._cached_info: tuple[tuple[Path, int, int], dict[str, Any]] | None = None

    def _default_tolerances(self) -> tuple[float, float]:
        if self.fp16:
            return FP16_ABSOLUTE_TOLERANCE, FP16_RELATIVE_TOLERANCE
        return ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE

    def check_runtime(self) -> None:
        _require_mnn()
        self._onnx.check_runtime()

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Export an intermediate ONNX graph in a scratch directory and convert it to ``path``."""
        _require_mnn()
        self._cached_info = None
        path.unlink(missing_ok=True)
        with TemporaryDirectory() as scratch:
            onnx_path = self._onnx.artifact_path(Path(scratch) / "source")
            self._onnx.write(graph, example, onnx_path)
            _convert_onnx_to_mnn(onnx_path, path, fp16=self.fp16)

    def metadata(self, path: Path) -> dict[str, Any]:
        """Read MNN engine version and graph tensor names directly from ``path``."""
        info = self._inspect_mnn(path)
        return {
            "fp16": self.fp16,
            "mnn_version": info.get("version"),
            "input_names": list(info.get("inputNames", ())),
            "output_names": list(info.get("outputNames", ())),
        }

    def load(self, path: Path) -> Runnable:
        """Load ``path`` as a dynamic MNN module on the high-precision CPU backend."""
        mnn = _require_mnn()
        info = self._inspect_mnn(path)
        input_names = list(info.get("inputNames", ()))
        output_names = list(info.get("outputNames", ()))
        try:
            runtime = mnn.nn.create_runtime_manager(({"backend": 0, "precision": "high"},))
            module = mnn.nn.load_module_from_file(
                str(path),
                input_names,
                output_names,
                runtime_manager=runtime,
                dynamic=True,
            )
        except Exception as exc:
            raise ExportError(f"Failed to load MNN model '{path.name}': {exc}") from exc

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            dtype_map = {
                np.dtype(np.float32): mnn.expr.dtype.float,
                np.dtype(np.float64): mnn.expr.dtype.double,
                np.dtype(np.int32): mnn.expr.dtype.int,
                np.dtype(np.int64): mnn.expr.dtype.int64,
                np.dtype(np.int8): mnn.expr.dtype.int8,
                np.dtype(np.uint8): mnn.expr.dtype.uint8,
            }
            inputs = []
            for tensor in tensors:
                array = tensor.detach().cpu().contiguous().numpy()
                mnn_dtype = dtype_map.get(array.dtype)
                if mnn_dtype is None:
                    supported = ", ".join(str(dt) for dt in dtype_map)
                    raise ExportError(
                        f"MNN input dtype '{array.dtype}' is not supported (supported: {supported}).",
                    )
                inputs.append(mnn.expr.const(array, list(array.shape), mnn.expr.NCHW, mnn_dtype))
            raw_outputs = module.onForward(inputs)
            converted = [mnn.expr.convert(item, mnn.expr.NCHW) for item in raw_outputs]
            return tuple(torch.from_numpy(np.array(item.read())) for item in converted)

        return run

    def _inspect_mnn(self, path: Path) -> dict[str, Any]:
        try:
            key = _file_key(path)
        except OSError as exc:
            raise ExportError(f"Failed to load MNN model '{path.name}': {exc}") from exc
        if self._cached_info is not None and self._cached_info[0] == key:
            return self._cached_info[1]

        mnn = _require_mnn()
        try:
            probe = mnn.nn.load_module_from_file(str(path), [], [])
            info: dict[str, Any] = probe.get_info()
        except Exception as exc:
            raise ExportError(f"Failed to load MNN model '{path.name}': {exc}") from exc
        self._cached_info = (key, info)
        return info


def _convert_onnx_to_mnn(onnx_path: Path, mnn_path: Path, *, fp16: bool) -> None:
    cmd = [
        sys.executable,
        "-c",
        _CONVERTER_SNIPPET,
        "-f",
        "ONNX",
        "--modelFile",
        str(onnx_path.resolve()),
        "--MNNModel",
        str(mnn_path.resolve()),
        "--bizCode",
        "MNN",
    ]
    if fp16:
        cmd.append("--fp16")

    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not mnn_path.is_file() or mnn_path.stat().st_size == 0:
        mnn_path.unlink(missing_ok=True)
        lines = [line.strip() for line in (completed.stderr or completed.stdout).splitlines() if line.strip()]
        details = " | ".join(lines[-3:]) or f"exit code {completed.returncode}"
        raise ExportError(f"MNN conversion failed for '{mnn_path.name}': {details}")
