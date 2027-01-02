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


def _contains_key(node: object, target: str) -> bool:
    if isinstance(node, dict):
        return target in node or any(_contains_key(value, target) for value in node.values())
    if isinstance(node, list):
        return any(_contains_key(item, target) for item in node)
    return False


def test_replace_directive_replaces_mapping_in_extends_and_mixins(
    write_yaml: Callable[[str, str], Path],
) -> None:
    write_yaml(
        "base.yaml",
        """
classes: {0: red, 1: green, 2: blue}
head: {_target_: linear, bias: true, dropout: 0.2}
callbacks: {ema: {decay: 0.99}}
""",
    )
    child = write_yaml(
        "child.yaml",
        """
extends: base.yaml
classes: {_replace_: true, 0: cat, 1: dog}
empty: {_replace_: true}
head: {_replace_: true, _target_: linear, bias: false}
callbacks: {_replace_: true}
""",
    )
    loaded = load_raw_config(child)
    assert loaded["classes"] == {0: "cat", 1: "dog"}
    assert loaded["empty"] == {}
    assert loaded["head"] == {"_target_": "linear", "bias": False}
    assert loaded["callbacks"] == {}

    write_yaml("mixin.yaml", "classes: {_replace_: true, 0: fox, 1: wolf}\n")
    combo = write_yaml("combo.yaml", "extends: [base.yaml, mixin.yaml]\n")
    assert load_raw_config(combo)["classes"] == {0: "fox", 1: "wolf"}

    # Single-merge consumption: a mixin with its own `extends` consumes `_replace_` against its own base.
    write_yaml("common.yaml", "classes: {0: a, 1: b}\n")
    write_yaml("ext_mixin.yaml", "extends: common.yaml\nclasses: {_replace_: true, 0: fox}\n")
    combo_ext = write_yaml("combo_ext.yaml", "extends: [base.yaml, ext_mixin.yaml]\n")
    assert load_raw_config(combo_ext)["classes"] == {0: "fox", 1: "green", 2: "blue"}


def test_replace_markers_never_leak_from_standalone_base_nested_or_list_items(
    write_yaml: Callable[[str, str], Path],
) -> None:
    standalone = write_yaml(
        "standalone.yaml",
        """
a: {_replace_: true, x: 1, nested: {_replace_: true, y: 2}}
items:
  - {_replace_: true, z: 3}
""",
    )
    loaded_standalone = load_raw_config(standalone)
    assert not _contains_key(loaded_standalone, "_replace_")
    assert loaded_standalone["a"] == {"x": 1, "nested": {"y": 2}}
    assert loaded_standalone["items"] == [{"z": 3}]
    assert load_raw_config(standalone, ["a.k=4"])["a"] == {"x": 1, "nested": {"y": 2}, "k": 4}

    write_yaml(
        "base.yaml",
        """
a: {_replace_: true, x: 1}
opt: {_target_: AdamW, lr: 0.01}
""",
    )
    child = write_yaml(
        "child.yaml",
        """
extends: base.yaml
a: {y: 2}
new_section: {_replace_: true, k: 1, inner: {_replace_: true, m: 2}}
replaced: {_replace_: true, sub: {_replace_: true, v: 9}}
opt: {_target_: SGD, nested: {_replace_: true, a: 1}}
steps:
  - {_replace_: true, s: 1}
""",
    )
    loaded_child = load_raw_config(child)
    assert not _contains_key(loaded_child, "_replace_")
    assert loaded_child["a"] == {"x": 1, "y": 2}
    assert loaded_child["new_section"] == {"k": 1, "inner": {"m": 2}}
    assert loaded_child["replaced"] == {"sub": {"v": 9}}
    assert loaded_child["opt"] == {"_target_": "SGD", "nested": {"a": 1}}
    assert loaded_child["steps"] == [{"s": 1}]


def test_container_type_switches_between_dict_and_list_in_extends_and_cli(
    write_yaml: Callable[[str, str], Path],
) -> None:
    dict_base = write_yaml("dict_base.yaml", "classes: {0: red, 1: green}\n")
    dict_to_list = write_yaml("dict_to_list.yaml", "extends: dict_base.yaml\nclasses: [cat, dog]\n")
    dict_to_empty_list = write_yaml("dict_to_empty_list.yaml", "extends: dict_base.yaml\nclasses: []\n")

    assert load_raw_config(dict_to_list)["classes"] == ["cat", "dog"]
    assert load_raw_config(dict_to_empty_list)["classes"] == []
    assert load_raw_config(dict_base, ["classes=[cat, dog]"])["classes"] == ["cat", "dog"]
    assert load_raw_config(dict_base, ["classes=[]"])["classes"] == []

    list_base = write_yaml("list_base.yaml", "classes: [red, green]\n")
    list_to_dict = write_yaml("list_to_dict.yaml", "extends: list_base.yaml\nclasses: {0: cat, 1: dog}\n")
    list_to_empty_dict = write_yaml("list_to_empty_dict.yaml", "extends: list_base.yaml\nclasses: {}\n")

    assert load_raw_config(list_to_dict)["classes"] == {0: "cat", 1: "dog"}
    assert load_raw_config(list_to_empty_dict)["classes"] == {}
    assert load_raw_config(list_base, ["classes={0: cat, 1: dog}"])["classes"] == {0: "cat", 1: "dog"}
    assert load_raw_config(list_base, ["classes={}"])["classes"] == {}
    for bad_index in ("classes[0]=cat", "classes.0=cat"):
        with pytest.raises(ConfigError, match="whole list") as exc_info:
            load_raw_config(list_base, [bad_index])
        assert str(exc_info.value).count("Invalid CLI override") == 1

    # Same-CLI list -> dict switch with sibling/nested dotted edits succeeds in any order.
    for args in (
        ["classes={a: {x: 1}}", "classes.a.y=2"],
        ["classes.a.y=2", "classes={a: {x: 1}}"],
        ["classes={_replace_: true, a: 1}", "classes.b=2"],
        ["classes.b=2", "classes={_replace_: true, a: 1}"],
        ["classes={_replace_: true, 0: cat}", "classes.1=dog"],
        ["classes.1=dog", "classes={_replace_: true, 0: cat}"],
        ["classes._replace_=true", "classes.0=cat"],
        ["classes.0=cat", "classes._replace_=true"],
    ):
        result = load_raw_config(list_base, args)["classes"]
        assert isinstance(result, dict)

    # Interpolated lists must also reject element-level edits instead of becoming dicts.
    interp_list = write_yaml(
        "interp_list.yaml",
        """
vars:
  size: [64, 64]
  alias: ${vars.size}
size: ${vars.alias}
train:
  tags: [t1, t2]
val: ${train}
""",
    )
    for bad_interp in ("size[0]=96", "size.0=96", "vars.alias[0]=96", "val.tags[0]=x", "val.tags.0=x"):
        with pytest.raises(ConfigError, match="whole list"):
            load_raw_config(interp_list, [bad_interp])

    # Bracketed dict keys containing dots must not bypass the list-element guard.
    dotted_key_list = write_yaml("dotted_key_list.yaml", "a:\n  b.c: [1, 2]\n")
    with pytest.raises(ConfigError, match="whole list"):
        load_raw_config(dotted_key_list, ["a[b.c][0]=9"])


@pytest.mark.parametrize("reverse", [False, True])
def test_replace_and_container_switches_preserve_interpolation_semantics(
    write_yaml: Callable[[str, str], Path],
    reverse: bool,
) -> None:
    dict_interp = write_yaml(
        "dict_interp.yaml",
        """
vars:
  pets: {0: red, 1: green}
base_classes: ${vars.pets}
classes: ${vars.pets}
""",
    )
    replaced = load_raw_config(dict_interp, ["classes={_replace_: true, 0: cat}"])
    assert replaced["base_classes"] == {0: "red", 1: "green"}
    assert replaced["classes"] == {0: "cat"}

    switched_to_list = load_raw_config(dict_interp, ["classes=[cat, dog]"])
    assert switched_to_list["base_classes"] == {0: "red", 1: "green"}
    assert switched_to_list["classes"] == ["cat", "dog"]

    list_interp = write_yaml(
        "list_interp.yaml",
        """
vars:
  pets: [red, green]
base_classes: ${vars.pets}
classes: ${vars.pets}
""",
    )
    switched_to_dict = load_raw_config(list_interp, ["classes={0: cat}"])
    assert switched_to_dict["base_classes"] == ["red", "green"]
    assert switched_to_dict["classes"] == {0: "cat"}

    chain = write_yaml(
        "chain.yaml",
        """
train:
  classes: {0: a, 1: b}
  tags: [t1, t2]
  seed: 1
val: ${train}
test: ${val}
""",
    )
    replace_args = ["val.classes={_replace_: true, 0: x}", "test.seed=2"]
    if reverse:
        replace_args.reverse()
    loaded_replace = load_raw_config(chain, replace_args)
    assert loaded_replace["train"]["classes"] == {0: "a", 1: "b"}
    assert loaded_replace["val"]["classes"] == {0: "x"}
    assert loaded_replace["test"]["classes"] == {0: "x"}
    assert loaded_replace["test"]["seed"] == 2

    switch_args = ["val.tags={0: k}", "test.classes=[only]"]
    if reverse:
        switch_args.reverse()
    loaded_switch = load_raw_config(chain, switch_args)
    assert loaded_switch["train"]["tags"] == ["t1", "t2"]
    assert loaded_switch["val"]["tags"] == {0: "k"}
    assert loaded_switch["test"]["tags"] == {0: "k"}
    assert loaded_switch["test"]["classes"] == ["only"]

    mandatory = write_yaml("mandatory.yaml", "vars:\n  opt: ???\noptimizer: ${vars.opt}\n")
    replacement = "optimizer={_replace_: true, _target_: SGD, lr: 0.1}"
    with pytest.raises(ConfigError, match=r"vars\.opt"):
        load_raw_config(mandatory, [replacement])
    filled = load_raw_config(mandatory, [replacement, "vars.opt={_target_: AdamW, weight_decay: 0.01}"])
    assert filled["optimizer"] == {"_target_": "SGD", "lr": 0.1}


def test_replace_and_container_switches_inside_vars_respect_struct_rules(
    write_yaml: Callable[[str, str], Path],
) -> None:
    base = write_yaml("base.yaml", "vars: {pets: {0: red, 1: green}}\nclasses: ${vars.pets}\n")
    child = write_yaml("child.yaml", "extends: base.yaml\nvars: {pets: {_replace_: true, 0: fox}}\n")

    assert load_raw_config(child)["classes"] == {0: "fox"}
    assert load_raw_config(base, ["vars.pets={_replace_: true, 0: fox, 3: wolf}"])["classes"] == {
        0: "fox",
        3: "wolf",
    }
    assert load_raw_config(base, ["vars.pets=[cat, dog]"])["classes"] == ["cat", "dog"]

    with pytest.raises(ConfigError, match=r"vars\.pets\._replace_"):
        load_raw_config(base, ["vars.pets._replace_=true"])


def test_cli_replace_supports_inline_dotted_mixed_and_any_order(
    write_yaml: Callable[[str, str], Path],
) -> None:
    base = write_yaml(
        "base.yaml",
        """
classes: {0: red, 1: green, 2: blue}
callbacks: {ema: {decay: 0.99}}
""",
    )
    assert load_raw_config(base, ["classes={_replace_: true, 0: cat, 1: dog}"])["classes"] == {0: "cat", 1: "dog"}

    dotted = ["classes._replace_=true", "classes.0=cat", "classes.1=dog"]
    assert load_raw_config(base, dotted)["classes"] == {"0": "cat", "1": "dog"}
    assert load_raw_config(base, list(reversed(dotted)))["classes"] == {"0": "cat", "1": "dog"}

    assert load_raw_config(base, ["classes={_replace_: true, 0: cat}", "classes.1=dog"])["classes"] == {
        0: "cat",
        "1": "dog",
    }
    assert load_raw_config(base, ["callbacks={_replace_: true}"])["callbacks"] == {}
    assert load_raw_config(base, ["callbacks._replace_=true"])["callbacks"] == {}


@pytest.mark.parametrize(
    ("yaml_content", "expected_path"),
    [
        ("_replace_: true\n", "_replace_"),
        ("vars: {_replace_: true, lr: 0.1}\n", r"vars\._replace_"),
        ("classes: {_replace_: false, 0: cat}\n", r"classes\._replace_"),
        ('classes: {_replace_: "true", 0: cat}\n', r"classes\._replace_"),
        ("classes: {_replace_: 1, 0: cat}\n", r"classes\._replace_"),
        ("classes: {_replace_: null, 0: cat}\n", r"classes\._replace_"),
        ('vars: {flag: true}\nclasses: {_replace_: "${vars.flag}", 0: cat}\n', r"classes\._replace_"),
        ("classes:\n  _replace_: ???\n  0: cat\n", r"classes\._replace_"),
    ],
)
def test_invalid_replace_directives_in_yaml_are_rejected(
    write_yaml: Callable[[str, str], Path],
    yaml_content: str,
    expected_path: str,
) -> None:
    cfg = write_yaml("bad_replace.yaml", yaml_content)
    with pytest.raises(ConfigError, match=expected_path):
        load_raw_config(cfg)


@pytest.mark.parametrize(
    ("override", "expected_path"),
    [
        ("_replace_=true", "_replace_"),
        ("vars={_replace_: true, lrr: 0.1}", r"vars\._replace_"),
        ("classes={_replace_: false, 0: cat}", r"classes\._replace_"),
        ("classes._replace_='true'", r"classes\._replace_"),
        ("classes._replace_=1", r"classes\._replace_"),
        ("classes._replace_=null", r"classes\._replace_"),
        ("classes._replace_='${vars.flag}'", r"classes\._replace_"),
        ("classes._replace_=???", r"classes\._replace_"),
    ],
)
def test_invalid_replace_directives_in_cli_are_rejected(
    write_yaml: Callable[[str, str], Path],
    override: str,
    expected_path: str,
) -> None:
    base = write_yaml("base.yaml", "vars: {flag: true, lr: 0.1}\nclasses: {0: red}\n")
    with pytest.raises(ConfigError, match=expected_path):
        load_raw_config(base, [override])


def test_load_config_replaces_inherited_class_vocabulary_via_replace_and_list(
    write_yaml: Callable[[str, str], Path],
) -> None:
    from mlfw.config import load_config

    base = write_yaml(
        "base.yaml",
        """
run: { name: replace_demo }
data:
  source: { _target_: table, path: train.csv }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, model_name: resnet18 }
tasks:
  label:
    _target_: classification
    target_encoder:
      _target_: label
      column: label
      classes: {0: red, 1: green, 2: blue}
training: { optimizer: { _target_: SGD, lr: 0.01 } }
""",
    )
    child = write_yaml(
        "child.yaml",
        """
extends: base.yaml
tasks:
  label:
    target_encoder:
      classes: {_replace_: true, 0: cat, 1: dog}
""",
    )

    from_yaml = load_config(child)
    yaml_encoder = from_yaml.tasks["label"].target_encoder
    assert yaml_encoder is not None
    assert yaml_encoder.extra_kwargs()["classes"] == {0: "cat", 1: "dog"}

    from_cli_dotted = load_config(
        base,
        [
            "tasks.label.target_encoder.classes._replace_=true",
            "tasks.label.target_encoder.classes.0=cat",
            "tasks.label.target_encoder.classes.1=dog",
        ],
    )
    dotted_encoder = from_cli_dotted.tasks["label"].target_encoder
    assert dotted_encoder is not None
    assert dotted_encoder.extra_kwargs()["classes"] == {"0": "cat", "1": "dog"}

    from_cli_list = load_config(base, ["tasks.label.target_encoder.classes=[cat, dog]"])
    list_encoder = from_cli_list.tasks["label"].target_encoder
    assert list_encoder is not None
    assert list_encoder.extra_kwargs()["classes"] == ["cat", "dog"]
