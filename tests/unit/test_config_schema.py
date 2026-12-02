"""Unit tests for ComponentConfig, signature-validated instantiate, coercers, and JSON Schema."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    SchedulerConfig,
    generate_json_schema,
    instantiate,
    instantiate_with_context,
    load_config,
    validate_experiment_components,
)
from mlfw.core import ComponentCatalog, ConfigError, Registry


@dataclass
class _DummyOptimizer:
    """Simple optimizer stub for instantiation tests."""

    lr: float = 1e-3
    momentum: float = 0.9


@dataclass
class _AcceptsDict:
    lr: float = 1e-3
    schedule: dict[str, object] | None = None


@dataclass
class _NeedsPath:
    location: Path


_NOT_CALLABLE = 42


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"_target_": "  "},
        {"_target_": ""},
        {"type": "adamw"},
    ],
)
def test_component_config_requires_non_empty_target(payload: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ComponentConfig.model_validate(payload)


def test_instantiate_validates_signature_and_builds_registered_or_custom() -> None:
    reg: Registry[object] = Registry("optimizers")
    reg.register("sgd")(_DummyOptimizer)
    reg.register("with_dict")(_AcceptsDict)

    built_builtin = instantiate(ComponentConfig(target="sgd", lr=0.1), reg)
    assert built_builtin == _DummyOptimizer(lr=0.1, momentum=0.9)

    built_custom = instantiate(ComponentConfig(target=f"{__name__}._DummyOptimizer", lr=0.02))
    assert built_custom == _DummyOptimizer(lr=0.02, momentum=0.9)

    built_plain_dict = instantiate(
        ComponentConfig(target="with_dict", lr=0.01, schedule={"type": "cosine", "T_max": 10}),
        reg,
    )
    assert built_plain_dict == _AcceptsDict(lr=0.01, schedule={"type": "cosine", "T_max": 10})

    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="sgd", typo_param=123), reg)

    with pytest.raises(ConfigError, match="Invalid nested component config"):
        instantiate(ComponentConfig(target="sgd", lr={"_target_": ""}), reg)

    with pytest.raises(ConfigError, match="conflicting framework-injected parameter"):
        instantiate(ComponentConfig(target="sgd", lr=0.1), reg, lr=0.2)


def test_instantiate_applies_injected_type_coercers() -> None:
    built = instantiate(
        ComponentConfig(target=f"{__name__}._NeedsPath", location="data/birds.csv"),
        coercers={Path: Path},
    )
    assert built == _NeedsPath(location=Path("data/birds.csv"))


def test_instantiate_with_context_passes_only_accepted_parameters_and_refuses_collisions() -> None:
    reg: Registry[_DummyOptimizer] = Registry("optimizers")
    reg.register("sgd")(_DummyOptimizer)

    built = instantiate_with_context(
        ComponentConfig(target="sgd", lr=0.05),
        reg,
        momentum=0.8,
        unused_context_arg="ignored",
    )
    assert built == _DummyOptimizer(lr=0.05, momentum=0.8)

    with pytest.raises(ConfigError, match="conflicting framework-injected parameter"):
        instantiate_with_context(ComponentConfig(target="sgd", lr=0.05), reg, lr=0.1)


@pytest.mark.parametrize(
    ("target", "expected_msg"),
    [
        ("no_dot", "where no registry is bound"),
        ("missing_pkg_xyz.module.Cls", "Failed to import module"),
        (f"{__name__}.MissingClass", "has no attribute"),
        (f"{__name__}._NOT_CALLABLE", "not callable"),
    ],
)
def test_instantiate_target_error_cases(target: str, expected_msg: str) -> None:
    with pytest.raises(ConfigError, match=expected_msg):
        instantiate(ComponentConfig(target=target))


def test_load_config_validates_experiment_yaml_and_supports_ssl(
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp_path = write_yaml(
        "exp.yaml",
        """
vars:
  size: 224
run:
  name: birds_v3
data:
  source: { _target_: csv, path: birds.csv }
  split: null
  inputs: { image: { _target_: image, column: image_path } }
transforms:
  image:
    train:
      - _target_: Resize
        height: ${vars.size}
        width: ${vars.size}
model:
  backbone: { _target_: timm, name: resnet18 }
tasks:
  contrastive:
    _target_: my_pkg.tasks.CustomContrastiveTask
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
  scheduler: { _target_: CosineAnnealingLR, T_max: 15, interval: step, monitor: val/loss }
callbacks:
  ema: { _target_: ema, decay: 0.999 }
""",
    )

    cfg = load_config(exp_path, overrides=["training.max_epochs=15", "callbacks.ema=null"])
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.data.split is None
    assert isinstance(cfg.training.scheduler, SchedulerConfig)
    assert cfg.training.scheduler.interval == "step"
    assert cfg.training.scheduler.monitor == "val/loss"
    assert cfg.training.scheduler.params() == {"T_max": 15}
    assert cfg.training.max_epochs == 15
    assert cfg.callbacks == {}


def test_load_config_rejects_unknown_transform_input_key(
    write_yaml: Callable[[str, str], Path],
) -> None:
    bad_transforms = write_yaml(
        "bad_transforms.yaml",
        """
data:
  source: { _target_: csv, path: birds.csv }
  inputs: { image: { _target_: image, column: image_path } }
transforms:
  img:
    train: []
model:
  backbone: { _target_: timm, name: resnet18 }
tasks:
  cls: { _target_: classification, target_column: label }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    with pytest.raises(ConfigError, match="Transform input keys"):
        load_config(bad_transforms)


def test_validate_experiment_components_checks_loaded_registries_and_dotted_paths(
    write_yaml: Callable[[str, str], Path],
) -> None:
    catalog = ComponentCatalog()
    opt_reg = catalog.registry("optimizers")
    opt_reg.register("sgd")(_DummyOptimizer)
    opt_reg.register("with_dict")(_AcceptsDict)

    valid_yaml = write_yaml(
        "valid.yaml",
        f"""
data:
  source: {{ _target_: csv, path: train.csv }}
  split: {{ _target_: random }}
  inputs: {{ image: {{ _target_: image }} }}
model:
  backbone: {{ _target_: {__name__}._DummyOptimizer, lr: 0.01 }}
tasks:
  y:
    _target_: classification
    loss: {{ _target_: {__name__}._AcceptsDict, schedule: {{ type: cosine }} }}
training:
  optimizer: {{ _target_: with_dict, lr: 0.001, schedule: {{ type: cosine }} }}
  scheduler: {{ _target_: torch.optim.lr_scheduler.ReduceLROnPlateau, factor: 0.5, interval: epoch, monitor: val/loss }}
""",
    )
    validate_experiment_components(load_config(valid_yaml), catalog)

    bad_opt = write_yaml(
        "bad_opt.yaml",
        """
data:
  source: { _target_: csv }
  split: { _target_: random }
  inputs: { image: { _target_: image } }
model:
  backbone: { _target_: timm }
tasks:
  y: { _target_: classification }
training:
  optimizer: { _target_: sgd, unknown_arg: 1 }
""",
    )
    with pytest.raises(ConfigError, match=r"\[training\.optimizer\].*does not accept"):
        validate_experiment_components(load_config(bad_opt), catalog)

    bad_target = write_yaml(
        "bad_target.yaml",
        """
data:
  source: { _target_: csv }
  split: { _target_: random }
  inputs: { image: { _target_: image } }
model:
  backbone: { _target_: missing_pkg_xyz.backbone.Net }
tasks:
  y: { _target_: classification }
training:
  optimizer: { _target_: sgd, lr: 0.01 }
""",
    )
    with pytest.raises(ConfigError, match=r"\[model\.backbone\].*Failed to import module"):
        validate_experiment_components(load_config(bad_target), catalog)


def test_generate_json_schema_introspects_registered_classes_and_fallbacks() -> None:
    catalog = ComponentCatalog()
    reg = catalog.registry("optimizers", fallback_modules=("torch.optim",))
    reg.register("sgd")(_DummyOptimizer)

    schema = generate_json_schema(catalog)
    opt_meta = schema["x-components"]["optimizers"]
    assert opt_meta["fallback_modules"] == ["torch.optim"]
    assert "lr" in opt_meta["registered"]["sgd"]["parameters"]
