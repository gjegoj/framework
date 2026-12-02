"""Unit tests for ComponentConfig, ExperimentConfig, target instantiation, and JSON Schema."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel, Field, ValidationError

from src.config import (
    ComponentConfig,
    ExperimentConfig,
    build_component,
    generate_json_schema,
    instantiate_target,
    load_config,
)
from src.core import ComponentCatalog, ConfigError, Registry


@dataclass
class _DummyOptimizer:
    lr: float
    momentum: float = 0.9


class _DummyOptimizerConfig(BaseModel):
    lr: float = Field(default=1e-3, gt=0.0)
    momentum: float = 0.9


_NOT_CALLABLE = 42


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"type": "adamw", "target": "pkg.Cls"},
        {"type": "  "},
        {"target": ""},
    ],
)
def test_component_config_requires_exactly_one_selector(payload: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="exactly one non-empty 'type' or 'target'"):
        ComponentConfig.model_validate(payload)


def test_component_config_params_returns_extra_fields() -> None:
    cfg = ComponentConfig(type="adamw", lr=3e-4, weight_decay=0.01)
    assert cfg.params() == {"lr": 3e-4, "weight_decay": 0.01}


def test_instantiate_target_builds_python_callable() -> None:
    target = f"{__name__}._DummyOptimizer"
    instance = instantiate_target(target, lr=0.05, momentum=0.8)
    assert instance == _DummyOptimizer(lr=0.05, momentum=0.8)


@pytest.mark.parametrize(
    ("target", "kwargs", "expected_msg"),
    [
        ("no_dot", {}, "expected dotted path"),
        ("missing_pkg_xyz.module.Cls", {}, "Failed to import module"),
        (f"{__name__}.MissingClass", {}, "has no attribute"),
        (f"{__name__}._NOT_CALLABLE", {}, "not callable"),
        (f"{__name__}._DummyOptimizer", {"unknown_arg": 1}, "Failed to instantiate"),
    ],
)
def test_instantiate_target_error_cases(
    target: str,
    kwargs: dict[str, object],
    expected_msg: str,
) -> None:
    with pytest.raises(ConfigError, match=expected_msg):
        instantiate_target(target, **kwargs)


def test_build_component_handles_registered_type_and_custom_target() -> None:
    reg: Registry[_DummyOptimizer] = Registry("optimizers")
    reg.register(
        "sgd",
        _DummyOptimizerConfig,
        factory=lambda cfg, **extra: _DummyOptimizer(lr=cfg.lr, momentum=cfg.momentum),
    )

    built_builtin = build_component(ComponentConfig(type="sgd", lr=0.1), reg)
    assert built_builtin == _DummyOptimizer(lr=0.1, momentum=0.9)

    built_custom = build_component(
        ComponentConfig(target=f"{__name__}._DummyOptimizer", lr=0.02),
        reg,
    )
    assert built_custom == _DummyOptimizer(lr=0.02, momentum=0.9)

    with pytest.raises(ConfigError, match="Invalid parameters for optimizers 'sgd'"):
        build_component(ComponentConfig(type="sgd", lr=-1.0), reg)


def test_load_config_validates_full_experiment_yaml(write_yaml: Callable[[str, str], Path]) -> None:
    exp_path = write_yaml(
        "exp.yaml",
        """
vars:
  size: 224
run:
  name: birds_v3
data:
  source: { type: csv, path: birds.csv }
  split: { type: stratified, column: label }
  inputs:
    image: { type: image, column: image_path }
  targets:
    species: { type: label, column: label }
transforms:
  image:
    train:
      - type: resize
        height: ${vars.size}
        width: ${vars.size}
model:
  backbone: { type: timm, name: resnet18 }
tasks:
  species:
    type: classification
    loss: { type: cross_entropy }
training:
  optimizer: { type: adamw, lr: 0.001 }
callbacks:
  ema: { type: ema, decay: 0.999 }
""",
    )

    cfg = load_config(exp_path, overrides=["training.max_epochs=15", "callbacks.ema=null"])
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.run.name == "birds_v3"
    assert cfg.training.max_epochs == 15
    assert cfg.callbacks == {}
    assert cfg.transforms["image"].train[0].params() == {"height": 224, "width": 224}


def test_load_config_rejects_unknown_top_level_field(write_yaml: Callable[[str, str], Path]) -> None:
    exp_path = write_yaml(
        "bad.yaml",
        """
unknown_section: true
data:
  source: { type: csv, path: birds.csv }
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
    with pytest.raises(ConfigError, match="Configuration validation failed"):
        load_config(exp_path)


def test_load_config_supports_ssl_empty_targets_and_custom_task_target(
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp_path = write_yaml(
        "ssl.yaml",
        """
data:
  source: { type: csv, path: images.csv }
  split: { type: random }
  inputs: { image: { type: image, column: path } }
model:
  backbone: { type: timm, name: resnet18 }
tasks:
  contrastive_pretrain:
    target: my_pkg.tasks.CustomContrastiveTask
    temperature: 0.07
training:
  optimizer: { type: adamw, lr: 0.001 }
""",
    )

    cfg = load_config(exp_path)
    assert cfg.data.targets == {}
    assert cfg.tasks["contrastive_pretrain"].target == "my_pkg.tasks.CustomContrastiveTask"
    assert cfg.tasks["contrastive_pretrain"].params() == {"temperature": 0.07}


def test_load_config_requires_explicit_optimizer(write_yaml: Callable[[str, str], Path]) -> None:
    exp_path = write_yaml(
        "no_opt.yaml",
        """
data:
  source: { type: csv, path: birds.csv }
  split: { type: random }
  inputs: { image: { type: image, column: path } }
  targets: { y: { type: label, column: y } }
model:
  backbone: { type: timm, name: resnet18 }
tasks:
  y: { type: classification }
training:
  max_epochs: 5
""",
    )
    with pytest.raises(ConfigError, match="optimizer"):
        load_config(exp_path)


def test_generate_json_schema_includes_registered_components() -> None:
    catalog = ComponentCatalog()
    catalog.get_registry("optimizers").register(
        "sgd",
        _DummyOptimizerConfig,
        factory=lambda cfg: cfg,
        description="Stochastic gradient descent",
    )

    schema = generate_json_schema(catalog)
    assert schema["title"] == "ML Framework v3 Experiment Configuration"
    assert "properties" in schema
    assert "optimizers" in schema["x-components"]
    assert schema["x-components"]["optimizers"]["sgd"]["description"] == "Stochastic gradient descent"
