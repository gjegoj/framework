"""Deprecated TorchScript exporter stub (removed in PyTorch 2.16+)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar, NoReturn

from torch import Tensor

from mlfw.core import ExportError
from mlfw.export.base import Exporter, Runnable
from mlfw.export.deployable import DeployableModel
from mlfw.export.registry import export_registry

log = logging.getLogger(__name__)

_DEPRECATED_MESSAGE = (
    "TorchScriptExporter is deprecated and unsupported on PyTorch 2.16+ "
    "(torch.jit.trace/save/load were removed). Use 'pt2' or 'onnx' instead."
)


def _raise_deprecated() -> NoReturn:
    log.warning("%s", _DEPRECATED_MESSAGE)
    raise ExportError(_DEPRECATED_MESSAGE)


@export_registry.register("torchscript")
class TorchScriptExporter(Exporter):
    """Deprecated placeholder kept for migration diagnostics; use ``pt2`` or ``onnx`` instead."""

    suffix: ClassVar[str] = "pt"

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Log a deprecation warning and raise ``ExportError`` guiding callers to ``pt2`` or ``onnx``."""
        del graph, example, path
        _raise_deprecated()

    def load(self, path: Path) -> Runnable:
        """Log a deprecation warning and raise ``ExportError`` guiding callers to ``pt2`` or ``onnx``."""
        del path
        _raise_deprecated()
