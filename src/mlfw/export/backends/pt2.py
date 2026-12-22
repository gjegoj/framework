"""PyTorch 2 ExportedProgram archive backend (`.pt2`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, cast

import torch
from torch import Tensor

from mlfw.core import ExportError
from mlfw.export.base import Exporter, Runnable, dynamic_batch_shapes
from mlfw.export.deployable import DeployableModel, as_outputs
from mlfw.export.registry import export_registry


@export_registry.register("pt2")
class Pt2Exporter(Exporter):
    """Export a ``DeployableModel`` to a ``.pt2`` archive via ``torch.export`` with a dynamic batch axis.

    Loaded in Python/PyTorch runtimes via ``torch.export.load(path).module()`` without needing
    training or model-definition source code.
    """

    suffix: ClassVar[str] = "pt2"

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Capture ``graph`` with a symbolic batch dimension and save it to ``path``."""
        try:
            with torch.no_grad():
                program = torch.export.export(graph, example, dynamic_shapes=dynamic_batch_shapes(example))
            torch.export.save(program, path)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise ExportError(f"PT2 export failed for '{path.name}': {exc}") from exc

    def load(self, path: Path) -> Runnable:
        """Reload the ``.pt2`` archive at ``path`` and return its executable module callable."""
        try:
            module = torch.export.load(path).module()
        except Exception as exc:
            raise ExportError(f"Failed to load PT2 archive '{path.name}': {exc}") from exc

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            with torch.no_grad():
                return as_outputs(cast(Any, module(*tensors)))

        return run
