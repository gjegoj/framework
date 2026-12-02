"""Unit tests for ExperimentConfig validation, component checks, and JSON Schema generation."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import (
    ExperimentConfig,
    SchedulerConfig,
    generate_json_schema,
    load_config,
    validate_experiment_components,
)
from mlfw.core import ComponentCatalog, ConfigError


@dataclass
class _StubComponent:
    lr: float = 1e-3
    schedule: dict[str, object] | None = None


def _experiment_yaml(
    *,
    backbone: str = "{ _target_: timm, name: resnet18 }",
    optimizer: str = "{ _target_: sgd, lr: 0.001 }",
    transforms: str = "",
    scheduler: str = "",
) -> str:
    transforms_block = f"transforms:\n{transforms}\n" if transforms else ""
    scheduler_line = f"\n  scheduler: {scheduler}" if scheduler else ""
    return f"""
data:
  source: {{ _target_: table, path: train.csv }}
  split: {{ _target_: random }}
  inputs: {{ image: {{ _target_: image, column: image_path }} }}
{transforms_block}model:
  backbone: {backbone}
tasks:
  y:
    _target_: classification
    loss: {{ _target_: {__name__}._StubComponent, schedule: {{ type: cosine }} }}
training:
  optimizer: {optimizer}{scheduler_line}
"""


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
  source: { _target_: table, path: birds.csv }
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
    assert cfg.training.max_epochs == 15
    assert cfg.callbacks == {}


@pytest.mark.parametrize("interval", ["epoch", "step"])
def test_scheduler_config_accepts_valid_intervals(interval: str) -> None:
    cfg = SchedulerConfig.model_validate(
        {"_target_": "CosineAnnealingLR", "T_max": 10, "interval": interval, "monitor": "val/loss"},
    )
    assert cfg.interval == interval
    assert cfg.monitor == "val/loss"
    assert cfg.params() == {"T_max": 10}


@pytest.mark.parametrize("bad_interval", ["batch", "invalid", ""])
def test_scheduler_config_rejects_invalid_interval(bad_interval: str) -> None:
    with pytest.raises(ValidationError):
        SchedulerConfig.model_validate({"_target_": "CosineAnnealingLR", "interval": bad_interval})


def test_load_config_rejects_unknown_transform_input_key(
    write_yaml: Callable[[str, str], Path],
) -> None:
    bad_path = write_yaml("bad_transforms.yaml", _experiment_yaml(transforms="  img:\n    train: []"))
    with pytest.raises(ConfigError, match="Transform input keys"):
        load_config(bad_path)


def test_validate_experiment_components_accepts_valid_loaded_and_dotted_components(
    write_yaml: Callable[[str, str], Path],
) -> None:
    catalog = ComponentCatalog()
    catalog.registry("optimizers").register("sgd")(_StubComponent)

    cfg_path = write_yaml(
        "valid.yaml",
        _experiment_yaml(
            backbone=f"{{ _target_: {__name__}._StubComponent, lr: 0.01 }}",
            optimizer="{ _target_: sgd, lr: 0.001, schedule: { type: cosine } }",
            scheduler=(
                "{ _target_: torch.optim.lr_scheduler.ReduceLROnPlateau, "
                "factor: 0.5, interval: epoch, monitor: val/loss }"
            ),
        ),
    )
    validate_experiment_components(load_config(cfg_path), catalog)


@pytest.mark.parametrize(
    ("yaml_overrides", "expected_msg"),
    [
        ({"optimizer": "{ _target_: sgd, unknown_arg: 1 }"}, r"\[training\.optimizer\].*does not accept"),
        ({"optimizer": "{ _target_: nonexistent_opt }"}, r"\[training\.optimizer\].*Unknown component"),
        ({"backbone": "{ _target_: missing_pkg_xyz.backbone.Net }"}, r"\[model\.backbone\].*Failed to import module"),
    ],
)
def test_validate_experiment_components_rejects_invalid_components(
    write_yaml: Callable[[str, str], Path],
    yaml_overrides: dict[str, str],
    expected_msg: str,
) -> None:
    catalog = ComponentCatalog()
    catalog.registry("optimizers").register("sgd")(_StubComponent)

    cfg_path = write_yaml("invalid.yaml", _experiment_yaml(**yaml_overrides))
    with pytest.raises(ConfigError, match=expected_msg):
        validate_experiment_components(load_config(cfg_path), catalog)


def test_generate_json_schema_introspects_registered_classes_and_fallbacks() -> None:
    catalog = ComponentCatalog()
    catalog.registry("optimizers", fallback_modules=("torch.optim",)).register("sgd")(_StubComponent)

    schema = generate_json_schema(catalog)
    opt_meta = schema["x-components"]["optimizers"]
    assert opt_meta["fallback_modules"] == ["torch.optim"]
    assert "lr" in opt_meta["registered"]["sgd"]["parameters"]
