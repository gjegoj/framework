"""Unit tests for the `mlfw` Typer CLI with explicit ComponentCatalog DI."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from mlfw.cli import app, create_app
from mlfw.core import ComponentCatalog

runner = CliRunner()


class _SampleAdamW:
    """Decoupled weight decay Adam optimizer."""

    def __init__(self, lr: float = 3e-4, weight_decay: float = 0.01) -> None:
        self.lr = lr
        self.weight_decay = weight_decay


@pytest.fixture
def isolated_cli() -> typer.Typer:
    catalog = ComponentCatalog()
    reg = catalog.registry("optimizers", fallback_modules=("torch.optim",))
    reg.register("adamw")(_SampleAdamW)
    return create_app(catalog)


def test_cli_validate_success_and_invalid(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp_path = write_yaml(
        "exp.yaml",
        """
data:
  source: { _target_: csv, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model:
  backbone: { _target_: timm, name: resnet18 }
tasks:
  y: { _target_: classification }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    ok_res = runner.invoke(isolated_cli, ["validate", str(exp_path), "training.max_epochs=7"])
    assert ok_res.exit_code == 0
    assert "_target_: AdamW" in ok_res.stdout
    assert "max_epochs: 7" in ok_res.stdout

    bad_path = write_yaml("bad.yaml", "unknown: true\n")
    bad_res = runner.invoke(isolated_cli, ["validate", str(bad_path)])
    assert bad_res.exit_code == 1

    bad_component_path = write_yaml(
        "bad_component.yaml",
        """
data:
  source: { _target_: csv, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
transforms:
  image:
    train:
      - _target_: Resize
        bad_height_param: 224
        width: 224
model:
  backbone: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    loss: { _target_: NotALoss }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    bad_comp_res = runner.invoke(app, ["validate", str(bad_component_path)])
    assert bad_comp_res.exit_code == 1
    assert "Resize" in bad_comp_res.stdout


def test_cli_list_and_inspect_registered_and_fallback_classes(isolated_cli: typer.Typer) -> None:
    list_res = runner.invoke(isolated_cli, ["list", "optimizers"])
    assert list_res.exit_code == 0
    assert "adamw" in list_res.stdout
    assert "torch.optim.*" in list_res.stdout

    reg_inspect = runner.invoke(isolated_cli, ["inspect", "optimizers", "adamw"])
    assert reg_inspect.exit_code == 0
    assert "weight_decay" in reg_inspect.stdout

    fallback_inspect = runner.invoke(isolated_cli, ["inspect", "optimizers", "RMSprop"])
    assert fallback_inspect.exit_code == 0
    assert "alpha" in fallback_inspect.stdout

    miss_res = runner.invoke(isolated_cli, ["inspect", "optimizers", "NoSuchOptim"])
    assert miss_res.exit_code == 1


def test_cli_inspect_native_albumentations_transform() -> None:
    res = runner.invoke(app, ["inspect", "transforms", "ColorJitter"])
    assert res.exit_code == 0
    assert "brightness_range" in res.stdout


def test_cli_schema_and_stubs(isolated_cli: typer.Typer, tmp_path: Path) -> None:
    out_file = tmp_path / "schema.json"
    res = runner.invoke(isolated_cli, ["schema", "--output", str(out_file)])
    assert res.exit_code == 0
    assert "optimizers" in json.loads(out_file.read_text(encoding="utf-8"))["x-components"]

    cfg = tmp_path / "exp.yaml"
    ckpt = tmp_path / "best.ckpt"
    assert runner.invoke(isolated_cli, ["train", str(cfg)]).exit_code == 2
    assert runner.invoke(isolated_cli, ["export", "--checkpoint", str(ckpt), "--config", str(cfg)]).exit_code == 2
