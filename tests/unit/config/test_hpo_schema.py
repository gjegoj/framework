"""Unit tests for HPO configuration schema validation, loading, and YAML formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mlfw.config import (
    CategoricalRange,
    ChoiceRange,
    ChoiceVariant,
    ComponentConfig,
    FloatRange,
    HpoConfig,
    IntRange,
    ObjectiveConfig,
    format_hpo_yaml,
    load_hpo_config,
)
from mlfw.core import ConfigError


def _valid_hpo_dict(**updates: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "lr_sweep",
        "base_config": "base.yaml",
        "objective": {"metric": "val/loss", "direction": "minimize"},
        "n_trials": 5,
        "search_space": {
            "training.optimizer.lr": {
                "type": "float",
                "low": 1e-4,
                "high": 1e-2,
                "log": True,
            }
        },
    }
    data.update(updates)
    return data


def test_load_hpo_config_resolves_relative_base_config_and_defaults(tmp_path: Path) -> None:
    nested_dir = tmp_path / "configs" / "hpo"
    nested_dir.mkdir(parents=True)
    hpo_path = nested_dir / "sweep.yaml"
    hpo_path.write_text(
        """
name: demo_sweep
base_config: ../base.yaml
objective:
  metric: val/auroc
  direction: maximize
search_space:
  training.optimizer.lr:
    type: float
    low: 1e-4
    high: 1e-2
    log: true
""".lstrip(),
        encoding="utf-8",
    )

    cfg = load_hpo_config(hpo_path)
    assert cfg.base_config == (nested_dir / "../base.yaml").resolve()
    assert cfg.base_config.is_absolute()
    assert cfg.sampler == ComponentConfig(target="TPESampler", seed=42)
    assert cfg.pruner == ComponentConfig(target="MedianPruner", n_startup_trials=5, n_warmup_steps=3)
    assert cfg.keep_checkpoints == "best"
    assert cfg.max_consecutive_failures == 5
    assert cfg.n_trials is None
    assert cfg.timeout_minutes is None
    assert cfg.clearml.project_name is None
    assert cfg.clearml.summary is True

    null_pruner_path = nested_dir / "sweep_no_pruner.yaml"
    null_pruner_path.write_text(
        """
name: demo_sweep
base_config: ../base.yaml
pruner: null
objective:
  metric: val/loss
  direction: minimize
search_space:
  training.optimizer.lr:
    type: float
    low: 1e-4
    high: 1e-2
""".lstrip(),
        encoding="utf-8",
    )

    null_pruner_cfg = load_hpo_config(null_pruner_path)
    assert null_pruner_cfg.pruner is None


def test_load_hpo_config_applies_cli_overrides(tmp_path: Path) -> None:
    hpo_path = tmp_path / "sweep.yaml"
    hpo_path.write_text(
        """
name: override_sweep
base_config: base.yaml
objective:
  metric: val/loss
  direction: minimize
n_trials: 3
keep_checkpoints: best
search_space:
  training.optimizer.lr:
    type: float
    low: 1e-4
    high: 1e-2
""".lstrip(),
        encoding="utf-8",
    )

    cfg = load_hpo_config(hpo_path, overrides=["n_trials=10", "pruner=null", "keep_checkpoints=none"])
    assert cfg.n_trials == 10
    assert cfg.pruner is None
    assert cfg.keep_checkpoints == "none"


@pytest.mark.parametrize(
    "updates",
    [
        {"search_space": {"lr": {"type": "float", "low": 1.0, "high": 1.0}}},
        {"search_space": {"lr": {"type": "float", "low": 2.0, "high": 1.0}}},
        {"search_space": {"lr": {"type": "float", "low": 0.1, "high": 1.0, "log": True, "step": 0.1}}},
        {"search_space": {"lr": {"type": "float", "low": 0.0, "high": 1.0, "log": True}}},
        {"search_space": {"lr": {"type": "float", "low": -1.0, "high": 1.0, "log": True}}},
        {"search_space": {"lr": {"type": "float", "low": 0.1, "high": 1.0, "step": 0.0}}},
        {"search_space": {"lr": {"type": "float", "low": 0.1, "high": 1.0, "step": -0.5}}},
        {"search_space": {"lr": {"type": "float", "low": True, "high": 2.0}}},
        {"search_space": {"lr": {"type": "float", "low": 0.0, "high": False}}},
        {"search_space": {"lr": {"type": "float", "low": float("inf"), "high": 2.0}}},
        {"search_space": {"lr": {"type": "float", "low": 0.0, "high": float("nan")}}},
        {"search_space": {"bs": {"type": "int", "low": 16, "high": 16}}},
        {"search_space": {"bs": {"type": "int", "low": 32, "high": 16}}},
        {"search_space": {"bs": {"type": "int", "low": 8, "high": 32, "step": 0}}},
        {"search_space": {"bs": {"type": "int", "low": 8, "high": 32, "log": True, "step": 2}}},
        {"search_space": {"bs": {"type": "int", "low": 0, "high": 32, "log": True}}},
        {"search_space": {"bs": {"type": "int", "low": True, "high": 32}}},
        {"search_space": {"opt": {"type": "categorical", "choices": []}}},
        {"search_space": {"model": {"type": "choice", "variants": {}}}},
        {"search_space": {"model": {"type": "choice", "variants": {" ": {}}}}},
        {"search_space": {}},
        {"objective": {"metric": "train/loss", "direction": "minimize"}},
        {"objective": {"metric": "val/ loss", "direction": "minimize"}},
        {"objective": {"metric": " ", "direction": "minimize"}},
        {"objective": {"metric": "val/", "direction": "minimize"}},
        {"n_trials": 0},
        {"timeout_minutes": 0},
        {"timeout_minutes": True},
        {"timeout_minutes": float("inf")},
        {"max_consecutive_failures": 0},
        {"base_config": "   "},
        {"name": "   "},
        {"extra_unknown_key": 123},
    ],
)
def test_hpo_schema_validates_search_node_constraints(updates: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        HpoConfig.model_validate(_valid_hpo_dict(**updates), by_alias=True, by_name=False)


def test_hpo_schema_accepts_int_bounds_for_float_and_timeout() -> None:
    cfg = HpoConfig.model_validate(
        _valid_hpo_dict(
            timeout_minutes=15,
            search_space={"x": {"type": "float", "low": 1, "high": 10, "step": 1}},
        ),
        by_alias=True,
        by_name=False,
    )
    assert cfg.timeout_minutes == 15.0
    node = cfg.search_space["x"]
    assert isinstance(node, FloatRange)
    assert node.low == 1.0
    assert node.high == 10.0
    assert node.step == 1.0


def test_hpo_schema_accepts_nested_choice_and_formats_yaml(tmp_path: Path) -> None:
    base_cfg = (tmp_path / "base.yaml").resolve()
    cfg = HpoConfig(
        name="nested_sweep",
        base_config=base_cfg,
        output_dir=tmp_path / "hpo_out",
        objective=ObjectiveConfig(metric="val/species/f1", direction="maximize"),
        n_trials=8,
        timeout_minutes=30.5,
        keep_checkpoints="all",
        max_consecutive_failures=2,
        overrides={"training.max_epochs": 5},
        pruner=None,
        search_space={
            "optimizer": ChoiceRange(
                type="choice",
                variants={
                    "adamw": ChoiceVariant(
                        overrides={"training.optimizer._target_": "adamw"},
                        params={
                            "training.optimizer.lr": FloatRange(type="float", low=1e-4, high=1e-2, log=True),
                            "training.optimizer.weight_decay": CategoricalRange(
                                type="categorical",
                                choices=[0.0, 1e-4, 1e-2],
                            ),
                        },
                    ),
                    "sgd": ChoiceVariant(
                        overrides={"training.optimizer._target_": "sgd"},
                        params={
                            "data.loader.batch_size": IntRange(type="int", low=16, high=64, step=16),
                            "model": ChoiceRange(
                                type="choice",
                                variants={
                                    "small": ChoiceVariant(overrides={"model.model_name": "resnet18"}),
                                    "large": ChoiceVariant(overrides={"model.model_name": "resnet50"}),
                                },
                            ),
                        },
                    ),
                },
            )
        },
    )

    rendered = format_hpo_yaml(cfg)
    yaml_path = tmp_path / "roundtrip.yaml"
    yaml_path.write_text(rendered, encoding="utf-8")

    reloaded = load_hpo_config(yaml_path)
    assert reloaded == cfg
    assert reloaded.pruner is None


def test_load_hpo_config_wraps_missing_and_invalid_yaml_in_config_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigError, match="not found"):
        load_hpo_config(missing_path)

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text("name: bad\nobjective: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_hpo_config(invalid_path)

    non_mapping_path = tmp_path / "list.yaml"
    non_mapping_path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_hpo_config(non_mapping_path)


def test_load_hpo_config_preserves_replace_markers_for_base_config(tmp_path: Path) -> None:
    from mlfw.config import load_config
    from mlfw.hpo.space import format_dotlist_override

    base_path = tmp_path / "base.yaml"
    base_path.write_text(
        """
run: { name: hpo_replace_demo }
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
        encoding="utf-8",
    )

    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text(
        """
name: replace_sweep
base_config: base.yaml
objective: { metric: val/loss, direction: minimize }
n_trials: 2
overrides:
  tasks.label.target_encoder.classes:
    _replace_: true
    "0": cat
    "1": dog
search_space:
  opt:
    type: choice
    variants:
      sgd:
        overrides:
          training.optimizer:
            _replace_: true
            _target_: SGD
            lr: 0.1
  tasks.label.target_encoder.classes:
    type: categorical
    choices:
      - _replace_: true
        "0": cat
        "1": dog
      - [cat, dog]
""",
        encoding="utf-8",
    )

    hpo = load_hpo_config(sweep_path)
    assert hpo.overrides["tasks.label.target_encoder.classes"]["_replace_"] is True
    opt_node = hpo.search_space["opt"]
    assert isinstance(opt_node, ChoiceRange)
    assert opt_node.variants["sgd"].overrides["training.optimizer"]["_replace_"] is True
    cls_node = hpo.search_space["tasks.label.target_encoder.classes"]
    assert isinstance(cls_node, CategoricalRange)
    assert cls_node.choices[0]["_replace_"] is True

    dotlist = [format_dotlist_override(key, value) for key, value in hpo.overrides.items()]
    exp = load_config(hpo.base_config, overrides=dotlist)
    encoder = exp.tasks["label"].target_encoder
    assert encoder is not None
    assert encoder.extra_kwargs()["classes"] == {"0": "cat", "1": "dog"}


def test_load_hpo_config_cli_override_replaces_hpo_mapping(tmp_path: Path) -> None:
    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text(
        """
name: cli_replace_sweep
base_config: base.yaml
objective: { metric: val/loss, direction: minimize }
n_trials: 2
overrides:
  training.max_epochs: 10
  training.lr: 0.01
search_space:
  training.optimizer.lr:
    type: float
    low: 1e-4
    high: 1e-2
    log: true
""",
        encoding="utf-8",
    )

    cfg = load_hpo_config(sweep_path, overrides=["overrides={_replace_: true, training.max_epochs: 3}"])
    assert cfg.overrides == {"training.max_epochs": 3}
