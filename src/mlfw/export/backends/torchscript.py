"""TorchScript traced model backend (`.pt`) for C++ `libtorch` and Triton runtimes."""

from __future__ import annotations

import warnings
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar, cast

import torch
from torch import Tensor

from mlfw.core import ExportError
from mlfw.export.base import Exporter, Runnable
from mlfw.export.deployable import DeployableModel, as_outputs
from mlfw.export.registry import export_registry


@contextmanager
def _suppress_jit_deprecation() -> Generator[None, None, None]:
    """Silence PyTorch's `torch.jit` authoring deprecation warnings when TorchScript was explicitly requested."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=r"`torch\.jit\.", category=FutureWarning)
        yield


@export_registry.register("torchscript")
class TorchScriptExporter(Exporter):
    """Export a ``DeployableModel`` via ``torch.jit.trace`` to ``.pt`` for C++ ``libtorch`` deployment."""

    suffix: ClassVar[str] = "pt"

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Trace ``graph`` on ``example`` and save the TorchScript archive to ``path``."""
        try:
            with torch.no_grad(), _suppress_jit_deprecation():
                traced = torch.jit.trace(graph, example, check_trace=False)
                torch.jit.save(traced, str(path))
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise ExportError(f"TorchScript export failed for '{path.name}': {exc}") from exc

    def load(self, path: Path) -> Runnable:
        """Load the traced TorchScript archive at ``path`` and return a positional callable."""
        try:
            with _suppress_jit_deprecation():
                module = torch.jit.load(str(path))
        except Exception as exc:
            raise ExportError(f"Failed to load TorchScript archive '{path.name}': {exc}") from exc

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            with torch.no_grad(), _suppress_jit_deprecation():
                return as_outputs(cast(Any, module(*tensors)))

        return run
