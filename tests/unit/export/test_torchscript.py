"""Unit tests for the deprecated TorchScriptExporter migration stub."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pytest
import torch

from mlfw.core import ExportError
from mlfw.export import DeployableModel, TorchScriptExporter, export_registry


def test_torchscript_exporter_remains_registered_as_deprecated_stub() -> None:
    assert export_registry.get("torchscript") is TorchScriptExporter
    assert TorchScriptExporter.suffix == "pt"


def test_torchscript_exporter_warns_and_raises_export_error(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    exporter = TorchScriptExporter()
    dummy_graph = cast(DeployableModel, torch.nn.Identity())
    example = (torch.randn(1, 3, 4, 4),)

    with caplog.at_level(logging.WARNING, logger="mlfw.export.backends.torchscript"):
        with pytest.raises(ExportError, match=r"PyTorch 2\.16\+.*pt2.*onnx"):
            exporter.write(dummy_graph, example, tmp_path / "model.pt")
        with pytest.raises(ExportError, match=r"PyTorch 2\.16\+.*pt2.*onnx"):
            exporter.load(tmp_path / "model.pt")

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert all("deprecated" in message.lower() for message in warnings)
