"""Unit tests for the OmegaConf-based YAML loader."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from mlfw.config import load_raw_config
from mlfw.core import ConfigError


def test_load_raw_config_extends_left_to_right_and_child_precedence(
    write_yaml: Callable[[str, str], Path],
) -> None:
    write_yaml(
        "base.yaml",
        """
run:
  name: base_run
  seed: 1
training:
  max_epochs: 10
""",
    )
    write_yaml(
        "mixin.yaml",
        """
training:
  max_epochs: 20
  lr: 0.001
""",
    )
    child = write_yaml(
        "exp/child.yaml",
        """
extends:
  - ../base.yaml
  - ../mixin.yaml
run:
  name: child_run
""",
    )

    loaded = load_raw_config(child)
    assert loaded["run"] == {"name": "child_run", "seed": 1}
    assert loaded["training"] == {"max_epochs": 20, "lr": 0.001}
    assert "extends" not in loaded


def test_load_raw_config_resolves_vars_cross_refs_and_now_and_strips_vars(
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp = write_yaml(
        "exp.yaml",
        """
vars:
  image_size: 224
run:
  name: birds
  year: "${now:%Y}"
  tag: "${run.name}_${vars.image_size}"
transforms:
  image:
    size: ${vars.image_size}
""",
    )

    loaded = load_raw_config(exp)
    assert "vars" not in loaded
    assert loaded["run"]["year"] == datetime.now().strftime("%Y")
    assert loaded["run"]["tag"] == "birds_224"
    assert loaded["transforms"]["image"]["size"] == 224


def test_load_raw_config_applies_dotlist_overrides_and_prunes_nulls(
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp = write_yaml(
        "exp.yaml",
        """
training:
  max_epochs: 10
callbacks:
  ema:
    decay: 0.999
  checkpoint:
    monitor: val/acc
export:
  onnx:
    opset: 17
  pt2: null
""",
    )

    loaded = load_raw_config(
        exp,
        overrides=["training.max_epochs=25", "callbacks.ema=null"],
        prune_null_sections=("callbacks", "export"),
    )
    assert loaded["training"]["max_epochs"] == 25
    assert loaded["callbacks"] == {"checkpoint": {"monitor": "val/acc"}}
    assert loaded["export"] == {"onnx": {"opset": 17}}


def test_load_raw_config_detects_cyclic_extends(
    write_yaml: Callable[[str, str], Path],
) -> None:
    a = write_yaml("a.yaml", "extends: b.yaml\n")
    write_yaml("b.yaml", "extends: a.yaml\n")

    with pytest.raises(ConfigError, match="Cyclic 'extends'"):
        load_raw_config(a)


@pytest.mark.parametrize(
    ("content", "expected_msg"),
    [
        ("extends: missing.yaml\n", "not found"),
        ("run:\n  name: '${vars.missing}'\n", "resolve config"),
        ("run:\n  name: '${data.missing}'\n", "resolve config"),
        ("- just\n- a\n- list\n", "must be a YAML mapping"),
    ],
)
def test_load_raw_config_raises_config_error_on_invalid_configs(
    write_yaml: Callable[[str, str], Path],
    content: str,
    expected_msg: str,
) -> None:
    cfg_path = write_yaml("bad.yaml", content)
    with pytest.raises(ConfigError, match=expected_msg):
        load_raw_config(cfg_path)


def test_load_raw_config_missing_root_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found"):
        load_raw_config(tmp_path / "nope.yaml")
