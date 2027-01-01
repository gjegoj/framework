"""Compile a deployable ONNX graph into a GPU-specific TensorRT engine."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

import torch
from torch import Tensor

from mlfw.core import ConfigError, ExportError
from mlfw.export.backends.onnx import OnnxExporter
from mlfw.export.base import Exporter, Runnable
from mlfw.export.deployable import DeployableModel
from mlfw.export.registry import export_registry

_TORCH_DTYPES = {
    "FLOAT": torch.float32,
    "HALF": torch.float16,
    "BF16": torch.bfloat16,
    "INT8": torch.int8,
    "UINT8": torch.uint8,
    "INT32": torch.int32,
    "INT64": torch.int64,
    "BOOL": torch.bool,
}


@cache
def _logger(trt: Any) -> Any:
    """TensorRT shares one logger across all live builders and runtimes."""
    return trt.Logger(trt.Logger.WARNING)


def _require_tensorrt() -> Any:
    try:
        import tensorrt
    except (ImportError, OSError) as exc:
        raise ConfigError("TensorRT requires 'mlfw[tensorrt]' and an NVIDIA GPU with CUDA.") from exc
    if not torch.cuda.is_available():
        raise ConfigError("TensorRT requires an NVIDIA GPU with CUDA to build or load an engine.")
    return tensorrt


def _require_fp16_conversion() -> tuple[Any, Any]:
    try:
        import onnx
        from onnxruntime.transformers.onnx_model import OnnxModel
    except ImportError as exc:
        raise ConfigError("Install 'mlfw[tensorrt]' with ONNX Runtime for FP16 conversion.") from exc

    return onnx, OnnxModel


def _convert_to_fp16(path: Path) -> None:
    """TensorRT 11 infers precision from the graph. Keep the public input and output types unchanged."""
    onnx, onnx_model = _require_fp16_conversion()
    model = onnx_model(onnx.load(path))
    model.convert_float_to_float16(use_symbolic_shape_infer=False, keep_io_types=True)
    model.save_model_to_file(str(path))


@export_registry.register("tensorrt")
class TensorRtExporter(Exporter):
    """Build a TensorRT engine for the current GPU with one batch profile and fixed sample shapes.

    Args:
        precision (str): Use the original FP32 graph or convert its internal floating-point operations to FP16.
        min_batch (int): Smallest batch accepted at inference.
        opt_batch (int): Batch for which the builder optimizes kernels.
        max_batch (int): Largest batch accepted at inference.
        opset (int | None): Operator set of the temporary ONNX graph.
        generic_names (bool): Replace domain names with positional ONNX names.
        workspace_mb (int | None): Workspace limit in MiB. By default TensorRT chooses the limit.
        atol (float | None): Absolute parity tolerance. Defaults to 1e-4 for FP32 and 1e-2 for FP16.
        rtol (float | None): Relative parity tolerance. Defaults to 1e-3 for FP32 and 1e-2 for FP16.
        verify (bool): Compare the engine to PyTorch at each distinct profile batch size.
    """

    suffix: ClassVar[str] = "engine"

    def __init__(
        self,
        *,
        precision: str = "fp32",
        min_batch: int = 1,
        opt_batch: int = 1,
        max_batch: int = 1,
        opset: int | None = None,
        generic_names: bool = False,
        workspace_mb: int | None = None,
        atol: float | None = None,
        rtol: float | None = None,
        verify: bool = True,
    ) -> None:
        if not isinstance(precision, str) or precision not in ("fp32", "fp16"):
            raise ConfigError(f"TensorRtExporter 'precision' must be 'fp32' or 'fp16', got {precision!r}.")
        batches = (min_batch, opt_batch, max_batch)
        if any(type(size) is not int for size in batches) or not 0 < min_batch <= opt_batch <= max_batch:
            raise ConfigError(
                f"TensorRtExporter requires integers 0 < min_batch <= opt_batch <= max_batch, got {batches!r}."
            )
        if workspace_mb is not None and (type(workspace_mb) is not int or workspace_mb <= 0):
            raise ConfigError(
                f"TensorRtExporter 'workspace_mb' must be a positive integer or None, got {workspace_mb!r}."
            )
        self.precision = precision
        super().__init__(atol=atol, rtol=rtol, verify=verify)
        self.min_batch = min_batch
        self.opt_batch = opt_batch
        self.max_batch = max_batch
        self.workspace_mb = workspace_mb
        self._onnx = OnnxExporter(opset=opset, generic_names=generic_names, verify=False)

    def _default_tolerances(self) -> tuple[float, float]:
        return (1e-2, 1e-2) if self.precision == "fp16" else super()._default_tolerances()

    def check_runtime(self) -> None:
        _require_tensorrt()
        self._onnx.check_runtime()
        if self.precision == "fp16":
            _require_fp16_conversion()

    def verify_batches(self, written_batch: int) -> tuple[int, ...]:
        return tuple(sorted({self.min_batch, self.opt_batch, self.max_batch}))

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Keep intermediate weights and precision conversions private to this build."""
        trt = _require_tensorrt()
        try:
            with TemporaryDirectory(dir=path.parent) as scratch:
                source = Path(scratch) / "source.onnx"
                self._onnx.write(graph, example, source)
                if self.precision == "fp16":
                    _convert_to_fp16(source)
                plan = self._build_engine(trt, source)
                staged = Path(scratch) / "model.engine"
                staged.write_bytes(memoryview(plan))
                staged.replace(path)
        except ConfigError, ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"TensorRT export failed for '{path.name}': {exc}") from exc

    def _build_engine(self, trt: Any, source: Path) -> Any:
        logger = _logger(trt)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(source)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise ExportError(f"TensorRT could not parse '{source.name}': {errors}")

        # Both precisions expose FP32 I/O. Persist the build choice in the serialized network name.
        network.name = self.precision
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        if self.workspace_mb is not None:
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_mb * 1024 * 1024)

        profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            sample = tuple(tensor.shape)[1:]
            profile.set_shape(
                tensor.name, (self.min_batch, *sample), (self.opt_batch, *sample), (self.max_batch, *sample)
            )
        if config.add_optimization_profile(profile) < 0:
            raise ExportError("TensorRT rejected the batch optimization profile.")
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise ExportError(f"TensorRT failed to build the {self.precision} engine from '{source.name}'.")
        return plan

    def metadata(self, path: Path) -> dict[str, Any]:
        """Read tensor order and the actual batch profile from the serialized engine."""
        model = _Engine(path)
        low, opt, high = model.engine.get_tensor_profile_shape(next(iter(model.inputs)), 0)
        return {
            "precision": model.engine.name,
            "batch": {"min": low[0], "opt": opt[0], "max": high[0]},
            "tensorrt_version": model.version,
            "device_name": torch.cuda.get_device_name(),
            "input_names": list(model.inputs),
            "output_names": list(model.outputs),
        }

    def load(self, path: Path) -> Runnable:
        """Load a trusted engine built for this GPU and TensorRT version."""
        return _Engine(path).runner()


class _Engine:
    """Own the native runtime for as long as its engine and execution context are in use."""

    def __init__(self, path: Path) -> None:
        trt = _require_tensorrt()
        self.version = trt.__version__
        try:
            self.runtime = trt.Runtime(_logger(trt))
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        except Exception as exc:
            raise ExportError(f"Failed to load TensorRT engine '{path.name}': {exc}") from exc
        if self.engine is None:
            raise ExportError(f"Failed to deserialize TensorRT engine '{path.name}'. Check GPU and TensorRT version.")

        self.inputs: dict[str, torch.dtype] = {}
        self.outputs: dict[str, torch.dtype] = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = self._dtype(name)
            else:
                self.outputs[name] = self._dtype(name)

    def _dtype(self, name: str) -> torch.dtype:
        dtype = self.engine.get_tensor_dtype(name)
        if dtype.name not in _TORCH_DTYPES:
            raise ExportError(f"TensorRT tensor '{name}' has unsupported dtype {dtype}.")
        return _TORCH_DTYPES[dtype.name]

    def _set_input_shapes(self, context: Any, tensors: tuple[Tensor, ...]) -> None:
        if len(tensors) != len(self.inputs):
            raise ExportError(f"TensorRT expected inputs {list(self.inputs)}, got {len(tensors)} tensors.")
        if any(tensor.ndim == 0 or tensor.shape[0] != tensors[0].shape[0] for tensor in tensors):
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise ExportError(f"TensorRT inputs {list(self.inputs)} must share a batch dimension, got {shapes}.")
        for (name, dtype), tensor in zip(self.inputs.items(), tensors, strict=True):
            if tensor.dtype != dtype:
                raise ExportError(f"TensorRT input '{name}' expects {dtype}, got {tensor.dtype}.")
            if not context.set_input_shape(name, tuple(tensor.shape)):
                raise ExportError(f"TensorRT rejected shape {tuple(tensor.shape)} for input '{name}'.")

    def runner(self) -> Runnable:
        """Reuse one context and stream across sequential verification batches."""
        context = self.engine.create_execution_context()
        if context is None:
            raise ExportError("TensorRT failed to create an execution context.")
        stream = torch.cuda.Stream()

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            self._set_input_shapes(context, tensors)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # TensorRT borrows raw pointers. Keep every buffer alive until the stream completes.
                buffers = {
                    name: tensor.detach().to("cuda").contiguous()
                    for name, tensor in zip(self.inputs, tensors, strict=True)
                }
                for name, dtype in self.outputs.items():
                    shape = tuple(context.get_tensor_shape(name))
                    if any(dim < 0 for dim in shape):
                        raise ExportError(f"TensorRT output '{name}' has unresolved shape {shape}.")
                    buffers[name] = torch.empty(shape, dtype=dtype, device="cuda")

                for name, buffer in buffers.items():
                    if not context.set_tensor_address(name, buffer.data_ptr()):
                        raise ExportError(f"TensorRT rejected the buffer for '{name}'.")
                success = context.execute_async_v3(stream.cuda_stream)
                stream.synchronize()
                if not success:
                    raise ExportError("TensorRT execution failed.")
                return tuple(buffers[name].cpu() for name in self.outputs)

        return run
