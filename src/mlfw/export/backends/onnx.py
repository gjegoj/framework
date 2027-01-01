"""ONNX export backend using PyTorch's dynamo exporter and ONNX Runtime verification."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import Tensor

from mlfw.core import ConfigError, ExportError
from mlfw.export.base import (
    Exporter,
    Runnable,
    dynamic_batch_shapes,
    resolve_tensor_names,
)
from mlfw.export.deployable import DeployableModel
from mlfw.export.registry import export_registry

_STANDARD_ONNX_DOMAINS = ("", "ai.onnx")
_EXTERNAL_DATA_SUFFIX = "data"
_CONVERTER_LOGGERS = ("onnxscript", "onnx_ir")


def _require_onnx() -> Any:
    try:
        import onnx
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise ConfigError(
            "Install the 'onnx' extra (e.g. `uv sync --extra onnx` or `pip install 'mlfw[onnx]'`) "
            "to enable ONNX model export."
        ) from exc
    return onnx


def _require_onnxruntime() -> Any:
    try:
        import onnxruntime
    except ImportError as exc:
        raise ConfigError(
            "Install the 'onnx' extra (e.g. `uv sync --extra onnx` or `pip install 'mlfw[onnx]'`) "
            "to verify ONNX model exports."
        ) from exc
    return onnxruntime


@contextmanager
def _quiet_converter_logs() -> Generator[None]:
    """Suppress internal INFO chatter from ``onnxscript`` and ``onnx_ir`` while preserving warnings."""
    loggers = [logging.getLogger(name) for name in _CONVERTER_LOGGERS]
    previous_levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"# The axis name: batch will not be used",
                category=UserWarning,
            )
            yield
    finally:
        for logger, level in zip(loggers, previous_levels, strict=True):
            logger.setLevel(level)


def _file_key(path: Path) -> tuple[Path, int, int]:
    stat = path.stat()
    return (path.resolve(), stat.st_mtime_ns, stat.st_size)


@export_registry.register("onnx")
class OnnxExporter(Exporter):
    """Export a ``DeployableModel`` to ``.onnx`` and verify numerical parity in ONNX Runtime.

    Args:
        opset (int | None): Target ONNX operator set version. ``None`` uses PyTorch's current default.
        optimize (bool): Run PyTorch's built-in ``onnxscript`` graph optimizer (BN fusion and constant folding).
            Defaults to ``True``.
        external_data (bool): Store weights in a companion ``<name>.onnx.data`` file (required above 2 GiB).
            Defaults to ``False``.
        generic_names (bool): Name tensors ``input``/``output`` (or ``input_0``/``output_0`` when multiple)
            instead of YAML domain names. Defaults to ``False``.
        atol (float | None): Absolute verification tolerance. Defaults to backend default ``1e-4``.
        rtol (float | None): Relative verification tolerance. Defaults to backend default ``1e-3``.
        verify (bool): Verify the written file in ONNX Runtime across batch sizes. Defaults to ``True``.
    """

    suffix: ClassVar[str] = "onnx"

    def __init__(
        self,
        *,
        opset: int | None = None,
        optimize: bool = True,
        external_data: bool = False,
        generic_names: bool = False,
        atol: float | None = None,
        rtol: float | None = None,
        verify: bool = True,
    ) -> None:
        super().__init__(atol=atol, rtol=rtol, verify=verify)
        if opset is not None and (type(opset) is not int or opset < 1):
            raise ConfigError(f"OnnxExporter 'opset' must be a positive integer or None, got {opset!r}.")
        if not isinstance(optimize, bool):
            raise ConfigError(f"OnnxExporter 'optimize' must be a bool, got {optimize!r}.")
        if not isinstance(external_data, bool):
            raise ConfigError(f"OnnxExporter 'external_data' must be a bool, got {external_data!r}.")
        if not isinstance(generic_names, bool):
            raise ConfigError(f"OnnxExporter 'generic_names' must be a bool, got {generic_names!r}.")
        self.opset = opset
        self.optimize = optimize
        self.external_data = external_data
        self.generic_names = generic_names
        self._cached_info: tuple[tuple[Path, int, int], dict[str, Any]] | None = None

    def check_runtime(self) -> None:
        _require_onnx()
        if self.verify:
            _require_onnxruntime()

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Export ``graph`` to ``path`` and verify that the requested ``opset`` was not silently replaced."""
        _require_onnx()
        self._cached_info = None
        sidecar = _external_data_path(path)
        sidecar.unlink(missing_ok=True)
        input_names = resolve_tensor_names(graph.input_names, prefix="input", generic=self.generic_names)
        output_names = resolve_tensor_names(graph.output_names, prefix="output", generic=self.generic_names)
        try:
            with torch.no_grad(), _quiet_converter_logs():
                torch.onnx.export(
                    graph,
                    example,
                    str(path),
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_shapes=dynamic_batch_shapes(example),
                    opset_version=self.opset,
                    external_data=self.external_data,
                    optimize=self.optimize,
                    dynamo=True,
                    verbose=False,
                )
        except Exception as exc:
            path.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
            raise ExportError(f"ONNX export failed for '{path.name}': {exc}") from exc

        if self.opset is not None:
            actual_opset = int(self._inspect_onnx(path)["opset"])
            if actual_opset != self.opset:
                self._cached_info = None
                path.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                raise ExportError(
                    f"ONNX export requested opset {self.opset}, but PyTorch wrote opset {actual_opset} "
                    f"because version conversion failed. Choose a supported opset (e.g. {actual_opset}).",
                )

    def sidecar_files(self, path: Path) -> tuple[Path, ...]:
        """Report ``<name>.onnx.data`` when external weight storage produced a companion file."""
        sidecar = _external_data_path(path)
        return (sidecar,) if sidecar.exists() else ()

    def metadata(self, path: Path) -> dict[str, Any]:
        """Read the actual ONNX operator set and graph tensor names recorded in ``path``."""
        return dict(self._inspect_onnx(path))

    def load(self, path: Path) -> Runnable:
        """Load ``path`` into ONNX Runtime on CPU using the input names stored in the ONNX graph."""
        onnxruntime = _require_onnxruntime()
        try:
            session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ExportError(f"Failed to load ONNX model '{path.name}': {exc}") from exc
        input_names = [item.name for item in session.get_inputs()]

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            feed = {name: tensor.detach().cpu().numpy() for name, tensor in zip(input_names, tensors, strict=True)}
            return tuple(torch.from_numpy(output) for output in session.run(None, feed))

        return run

    def _inspect_onnx(self, path: Path) -> dict[str, Any]:
        try:
            key = _file_key(path)
        except OSError as exc:
            raise ExportError(f"Failed to inspect ONNX model '{path.name}': {exc}") from exc
        if self._cached_info is not None and self._cached_info[0] == key:
            return self._cached_info[1]

        onnx = _require_onnx()
        try:
            model = onnx.load(str(path), load_external_data=False)
            versions = [entry.version for entry in model.opset_import if entry.domain in _STANDARD_ONNX_DOMAINS]
            info: dict[str, Any] = {
                "opset": max(versions, default=0),
                "optimized": self.optimize,
                "input_names": [item.name for item in model.graph.input],
                "output_names": [item.name for item in model.graph.output],
            }
        except Exception as exc:
            raise ExportError(f"Failed to inspect ONNX model '{path.name}': {exc}") from exc
        self._cached_info = (key, info)
        return info


def _external_data_path(path: Path) -> Path:
    return Path(f"{path}.{_EXTERNAL_DATA_SUFFIX}")
