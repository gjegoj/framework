"""Unit tests for the `mlfw` Typer CLI."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, Field
from typer.testing import CliRunner

import src.cli as cli_module
from src.core import ComponentCatalog

runner = CliRunner()


class _SampleAdamWConfig(BaseModel):
    lr: float = Field(default=3e-4, description="Learning rate")
    weight_decay: float = Field(default=0.01, description="Weight decay coefficient")


@pytest.fixture
def populated_catalog(monkeypatch: pytest.MonkeyPatch) -> ComponentCatalog:
    catalog = ComponentCatalog()
    catalog.get_registry("optimizers").register(
        "adamw",
        _SampleAdamWConfig,
        factory=lambda cfg: cfg,
        description="Decoupled weight decay Adam",
    )
    monkeypatch.setattr(cli_module, "CATALOG", catalog)
    return catalog


def test_cli_validate_success_and_overrides(write_yaml: Callable[[str, str], Path]) -> None:
    exp_path = write_yaml(
        "exp.yaml",
        """
data:
  source: { type: csv, path: train.csv }
  split: { type: random }
  inputs: { image: { type: image, column: path } }
  targets: { y: { type: label, column: y } }
model:
  backbone: { type: timm, name: resnet18 }
tasks:
  y: { type: classification }
training:
  optimizer: { type: adamw, lr: 0.001 }
""",
    )

    result = runner.invoke(cli_module.app, ["validate", str(exp_path), "training.max_epochs=7"])
    assert result.exit_code == 0
    assert "Configuration is valid." in result.stdout
    assert "max_epochs: 7" in result.stdout


def test_cli_validate_invalid_returns_exit_1(write_yaml: Callable[[str, str], Path]) -> None:
    bad_path = write_yaml("bad.yaml", "unknown: true\n")
    result = runner.invoke(cli_module.app, ["validate", str(bad_path)])
    assert result.exit_code == 1
    assert "Config error:" in result.stdout


def test_cli_list_all_single_and_unknown_category(populated_catalog: ComponentCatalog) -> None:
    del populated_catalog
    all_res = runner.invoke(cli_module.app, ["list"])
    assert all_res.exit_code == 0
    assert "optimizers" in all_res.stdout
    assert "adamw" in all_res.stdout

    cat_res = runner.invoke(cli_module.app, ["list", "optimizers"])
    assert cat_res.exit_code == 0
    assert "Decoupled weight decay Adam" in cat_res.stdout

    err_res = runner.invoke(cli_module.app, ["list", "missing_cat"])
    assert err_res.exit_code == 1
    assert "Unknown category" in err_res.stdout


def test_cli_inspect_shows_fields_and_handles_missing(populated_catalog: ComponentCatalog) -> None:
    del populated_catalog
    ok_res = runner.invoke(cli_module.app, ["inspect", "optimizers", "adamw"])
    assert ok_res.exit_code == 0
    assert "weight_decay" in ok_res.stdout
    assert "Learning rate" in ok_res.stdout

    miss_res = runner.invoke(cli_module.app, ["inspect", "optimizers", "sgd"])
    assert miss_res.exit_code == 1
    assert "Unknown component" in miss_res.stdout


def test_cli_schema_stdout_and_file_output(populated_catalog: ComponentCatalog, tmp_path: Path) -> None:
    del populated_catalog
    stdout_res = runner.invoke(cli_module.app, ["schema"])
    assert stdout_res.exit_code == 0
    parsed = json.loads(stdout_res.stdout)
    assert "optimizers" in parsed["x-components"]

    out_file = tmp_path / "schemas" / "schema.json"
    file_res = runner.invoke(cli_module.app, ["schema", "--output", str(out_file)])
    assert file_res.exit_code == 0
    assert out_file.is_file()
    assert json.loads(out_file.read_text(encoding="utf-8"))["title"] == parsed["title"]


def test_cli_train_and_export_stubs_exit_2(tmp_path: Path) -> None:
    cfg = tmp_path / "exp.yaml"
    ckpt = tmp_path / "best.ckpt"
    train_res = runner.invoke(cli_module.app, ["train", str(cfg)])
    export_res = runner.invoke(cli_module.app, ["export", "--checkpoint", str(ckpt), "--config", str(cfg)])
    assert train_res.exit_code == 2
    assert export_res.exit_code == 2
