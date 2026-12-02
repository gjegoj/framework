"""Real no-network classification runs."""

import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import lightning
import pytest
import timm
import torch
from typer.testing import CliRunner

from mlfw.cli import app
from mlfw.config import load_config
from mlfw.pipeline import run_experiment

pytestmark = pytest.mark.e2e


def test_classification_run_updates_weights_and_saves_complete_checkpoint(
    classification_config: Callable[[], Path],
) -> None:
    config_path = classification_config()
    config = load_config(config_path)
    lightning.seed_everything(config.run.seed)
    initial_backbone = timm.create_model("resnet18", pretrained=False, num_classes=0).state_dict()

    result = run_experiment(config)

    assert result.best_checkpoint is not None and result.best_checkpoint.is_file()
    assert math.isfinite(result.metrics["train/loss"])
    assert math.isfinite(result.metrics["val/loss"])
    assert math.isfinite(result.metrics["test/loss"])
    for stage in ("train", "val", "test"):
        assert 0.0 <= result.metrics[f"{stage}/shade/accuracy"] <= 1.0

    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    assert any(name.startswith("model.backbone.") for name in state)
    assert any(name.startswith("model.heads.shade.") for name in state)
    assert not torch.equal(state["model.backbone.conv1.weight"], initial_backbone["conv1.weight"])


def test_cli_train_runs_same_config_and_installed_command_is_available(
    classification_config: Callable[[], Path],
) -> None:
    result = CliRunner().invoke(app, ["train", str(classification_config())])

    assert result.exit_code == 0, result.output
    assert "train/loss" in result.output
    assert "best.ckpt" in result.output

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    installed = subprocess.run(["mlfw", "--help"], capture_output=True, text=True, env=env, check=False)
    assert installed.returncode == 0, installed.stderr
    for command in ("train", "validate", "list", "inspect", "schema", "export"):
        assert command in installed.stdout
