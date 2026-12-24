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


@pytest.mark.parametrize("argument", ["callbacks.checkpoint", "callbacks.checkpoint=", " =1", "run.name= ", "x=[1,"])
def test_invalid_override_identifies_argument(write_yaml: Callable[[str, str], Path], argument: str) -> None:
    config = write_yaml("base.yaml", "callbacks: {checkpoint: {monitor: val/loss}}")
    with pytest.raises(ConfigError) as error:
        load_raw_config(config, [argument])
    assert argument in str(error.value)


@pytest.mark.parametrize("content", ["{}", "vars: null", "vars: {lr: 0.001}"])
def test_cli_cannot_create_variables(write_yaml: Callable[[str, str], Path], content: str) -> None:
    config = write_yaml("base.yaml", content)
    with pytest.raises(ConfigError, match=r"vars\.lrr"):
        load_raw_config(config, ["vars.lrr=0.1"])


def test_cli_can_only_edit_existing_nested_variables(write_yaml: Callable[[str, str], Path]) -> None:
    config = write_yaml("base.yaml", "vars: {train: {lr: 0.001}}\nrate: ${vars.train.lr}")
    assert load_raw_config(config, ["vars.train.lr=0.1"]) == {"rate": 0.1}
    for argument in ("vars.train.lrr=0.1", "vars.train.lr.value=0.1"):
        with pytest.raises(ConfigError) as error:
            load_raw_config(config, [argument])
        assert argument in str(error.value)


@pytest.mark.parametrize("argument", ["vars.lr.nested=1", "vars[lr].nested=1", "vars.lr[nested]=1"])
def test_required_variable_can_be_filled_but_has_no_declared_children(
    write_yaml: Callable[[str, str], Path], argument: str
) -> None:
    config = write_yaml("base.yaml", "vars:\n  lr: ???\nrate: ${vars.lr}")
    with pytest.raises(ConfigError) as error:
        load_raw_config(config, [argument])
    assert argument in str(error.value)
    assert load_raw_config(config, ["vars.lr=0.1"]) == {"rate": 0.1}


def test_overriding_a_reference_keeps_required_variables_mandatory(write_yaml: Callable[[str, str], Path]) -> None:
    config = write_yaml("base.yaml", "vars:\n  opt: ???\noptimizer: ${vars.opt}")
    replacement = "optimizer={_target_: SGD, lr: 0.1}"
    with pytest.raises(ConfigError, match=r"vars\.opt"):
        load_raw_config(config, [replacement])
    loaded = load_raw_config(config, [replacement, "vars.opt={_target_: AdamW, weight_decay: 0.01}"])
    assert loaded["optimizer"] == {"_target_": "SGD", "lr": 0.1}


def test_cli_can_set_inherited_and_newly_declared_variables(write_yaml: Callable[[str, str], Path]) -> None:
    write_yaml("base.yaml", "vars:\n  lr: ???\nrate: ${vars.lr}")
    config = write_yaml("child.yaml", "extends: base.yaml\nvars: {size: [64, 64]}\nsize: ${vars.size}")
    overrides = ["vars.lr=0.1", "vars.size=[96,128]", "data.max_samples=64", "run.name=''"]
    assert load_raw_config(config, overrides) == {
        "rate": 0.1,
        "size": [96, 128],
        "data": {"max_samples": 64},
        "run": {"name": ""},
    }
    with pytest.raises(ConfigError, match="whole list"):
        load_raw_config(config, ["vars.size[0]=96"])


def test_component_swaps_replace_only_the_changed_mapping(write_yaml: Callable[[str, str], Path]) -> None:
    write_yaml(
        "base.yaml",
        """
vars: {lr: 0.001}
training:
  optimizer: {_target_: AdamW, lr: 0.001, weight_decay: 0.01}
  scheduler: {_target_: StepLR, step_size: 2, gamma: 0.1}
""",
    )
    child = write_yaml(
        "child.yaml",
        """
extends: base.yaml
training:
  optimizer: {_target_: SGD, lr: "${vars.lr}"}
  scheduler: {_target_: StepLR, step_size: 3}
""",
    )
    training = load_raw_config(child, ["vars.lr=0.1"])["training"]
    assert training["optimizer"] == {"_target_": "SGD", "lr": 0.1}
    assert training["scheduler"] == {"_target_": "StepLR", "step_size": 3, "gamma": 0.1}

    overrides = ["training.optimizer._target_=AdamW", "training.scheduler.gamma=0.5"]
    training = load_raw_config(child, overrides)["training"]
    assert training["optimizer"] == {"_target_": "AdamW"}
    assert training["scheduler"] == {"_target_": "StepLR", "step_size": 3, "gamma": 0.5}


def test_patching_a_reference_preserves_the_original_component(write_yaml: Callable[[str, str], Path]) -> None:
    config = write_yaml("base.yaml", "val: {_target_: resize, size: 32}\ntest: ${val}")
    loaded = load_raw_config(config, ["test.seed=1"])
    assert loaded["test"] == {"_target_": "resize", "size": 32, "seed": 1}
    assert loaded["val"] == {"_target_": "resize", "size": 32}
    assert load_raw_config(config, ["test._target_=identity"])["test"] == {"_target_": "identity"}


@pytest.mark.parametrize("reverse", [False, True])
def test_cli_component_switch_keeps_explicit_arguments_in_any_order(
    write_yaml: Callable[[str, str], Path], reverse: bool
) -> None:
    config = write_yaml("base.yaml", "optimizer: {_target_: AdamW, lr: 0.001, weight_decay: 0.01}")
    args = ["optimizer.lr=0.1", "optimizer._target_=SGD"]
    if reverse:
        args.reverse()
    assert load_raw_config(config, args)["optimizer"] == {"_target_": "SGD", "lr": 0.1}
    assert load_raw_config(config, [*args, "optimizer.lr=0.2"])["optimizer"] == {"_target_": "SGD", "lr": 0.2}
    assert load_raw_config(config, ["optimizer._target_=' AdamW '"])["optimizer"]["lr"] == 0.001


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("source", ["{steps: [resize128], seed: 42}", "${train}"])
def test_local_override_uses_updated_reference_in_any_order(
    write_yaml: Callable[[str, str], Path], reverse: bool, source: str
) -> None:
    config = write_yaml("base.yaml", "train: {steps: [resize128], seed: 42}\nval: " + source + "\ntest: ${val}")
    args = ["val.steps=[resize64]", "test.seed=1"]
    if reverse:
        args.reverse()
    loaded = load_raw_config(config, args)
    assert loaded["train"] == {"steps": ["resize128"], "seed": 42}
    assert loaded["val"] == {"steps": ["resize64"], "seed": 42}
    assert loaded["test"] == {"steps": ["resize64"], "seed": 1}


def test_interpolated_selectors_are_rejected_before_composing_layers(write_yaml: Callable[[str, str], Path]) -> None:
    write_yaml("base.yaml", 'vars: {name: AdamW}\noptimizer: {_target_: "${vars.name}"}')
    child = write_yaml("child.yaml", "extends: base.yaml\noptimizer: {_target_: SGD}")
    with pytest.raises(ConfigError, match=r"optimizer\._target_"):
        load_raw_config(child)

    config = write_yaml("valid.yaml", "vars: {name: Resize}\ntrain: {steps: []}")
    with pytest.raises(ConfigError, match=r"train\.steps\[0\]\._target_"):
        load_raw_config(config, ['train.steps=[{_target_: "${vars.name}"}]'])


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


def test_load_config_resolves_explicit_run_identity_and_output_dir(write_yaml: Callable[[str, str], Path]) -> None:
    import re

    from mlfw.config import load_config

    cfg_path = write_yaml(
        "run_explicit.yaml",
        """
run:
  project: pet
  name: "${now:%Y-%m-%d}/${now:%H-%M-%S}"
  output_dir: "runs/${run.project}/${run.name}"
data:
  source: { _target_: table, path: train.csv }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, model_name: resnet18 }
tasks:
  label: { _target_: classification, target_encoder: { _target_: label, column: label, classes: [cat, dog] } }
training: { optimizer: { _target_: SGD, lr: 0.01 } }
callbacks:
  checkpoint: { _target_: ModelCheckpoint, dirpath: "${run.output_dir}/checkpoints" }
tracking:
  clearml: { _target_: clearml, project_name: "${run.project}", task_name: "${run.name}" }
""",
    )
    loaded = load_config(cfg_path)
    assert loaded.run.project == "pet"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}/\d{2}-\d{2}-\d{2}", loaded.run.name)
    assert loaded.run.output_dir == Path("runs/pet") / loaded.run.name
    assert loaded.callbacks["checkpoint"].extra_kwargs()["dirpath"] == f"runs/pet/{loaded.run.name}/checkpoints"
    assert loaded.tracking["clearml"].extra_kwargs()["project_name"] == "pet"
    assert loaded.tracking["clearml"].extra_kwargs()["task_name"] == loaded.run.name

    overridden = load_config(cfg_path, ["run.project=dogs", "run.name=exp1"])
    assert overridden.run.output_dir == Path("runs/dogs/exp1")
    assert overridden.callbacks["checkpoint"].extra_kwargs()["dirpath"] == "runs/dogs/exp1/checkpoints"
    assert overridden.tracking["clearml"].extra_kwargs()["project_name"] == "dogs"
    assert overridden.tracking["clearml"].extra_kwargs()["task_name"] == "exp1"

    explicit = load_config(cfg_path, ["run.output_dir=/tmp/custom"])
    assert explicit.run.project == "pet"
    assert explicit.run.output_dir == Path("/tmp/custom")

    missing_name = write_yaml(
        "run_missing_name.yaml",
        """
run: { project: pet }
data:
  source: { _target_: table, path: train.csv }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, model_name: resnet18 }
tasks:
  label: { _target_: classification, target_encoder: { _target_: label, column: label, classes: [cat, dog] } }
training: { optimizer: { _target_: SGD, lr: 0.01 } }
""",
    )
    with pytest.raises(ConfigError, match="name"):
        load_config(missing_name)
