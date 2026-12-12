"""Unit tests for ExperimentConfig validation, component checks, and JSON Schema generation."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import (
    ComponentConfig,
    DataConfig,
    ExperimentConfig,
    LoaderConfig,
    ModelConfig,
    SchedulerConfig,
    TaskConfig,
    TrainingConfig,
    load_config,
    validate_experiment_components,
)
from mlfw.core import Category, ComponentCatalog, ConfigError


@dataclass
class _StubComponent:
    lr: float = 1e-3
    schedule: dict[str, object] | None = None


class _FlexibleComponent:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class _TargetStub:
    def __init__(self, name: str, column: str) -> None:
        self.name = name
        self.column = column


def _validation_catalog() -> ComponentCatalog:
    catalog = ComponentCatalog()
    for category, name in (
        (Category.SOURCES, "table"),
        (Category.SPLITS, "random"),
        (Category.INPUTS, "image"),
        (Category.MODELS, "timm"),
        (Category.TASKS, "classification"),
    ):
        catalog.registry(category).register(name)(_FlexibleComponent)
    catalog.registry(Category.SPLITS).register("stratified")(_FlexibleComponent)
    catalog.registry(Category.TARGETS, injected_params=("name",)).register("label")(_TargetStub)
    catalog.registry(Category.OPTIMIZERS, injected_params=("params",)).register("sgd")(_StubComponent)
    catalog.registry(Category.SCHEDULERS, injected_params=("optimizer",))
    return catalog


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
{transforms_block}model: {backbone}
tasks:
  y:
    _target_: classification
    target_encoder: {{ _target_: label, column: label }}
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
  train:
    _target_: albumentations
    steps:
      - _target_: Resize
        height: ${vars.size}
        width: ${vars.size}
model: { _target_: timm, name: resnet18 }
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


def test_load_config_resolves_target_encoder_column_interpolation(
    write_yaml: Callable[[str, str], Path],
) -> None:
    path = write_yaml(
        "target_encoder.yaml",
        """
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: stratified, column: "${tasks.breed.target_encoder.column}" }
  inputs: { image: { _target_: image, column: image_path } }
model: { _target_: timm, name: resnet18 }
tasks:
  breed:
    _target_: classification
    target_encoder: { _target_: label, column: breed }
training:
  optimizer: { _target_: sgd, lr: 0.001 }
""",
    )

    config = load_config(path)
    assert config.data.split is not None
    assert config.data.split.params()["column"] == "breed"
    assert config.tasks["breed"].target_encoder == ComponentConfig(target="label", column="breed")
    validate_experiment_components(config, _validation_catalog())


def test_load_config_rejects_unknown_transform_stage_key(
    write_yaml: Callable[[str, str], Path],
) -> None:
    bad_path = write_yaml("bad_transforms.yaml", _experiment_yaml(transforms="  training: []"))
    with pytest.raises(ConfigError, match="training"):
        load_config(bad_path)


def test_validate_experiment_components_accepts_valid_loaded_and_dotted_components(
    write_yaml: Callable[[str, str], Path],
) -> None:
    catalog = _validation_catalog()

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
        ({"backbone": "{ _target_: missing_pkg_xyz.backbone.Net }"}, r"\[model\].*Failed to import module"),
    ],
)
def test_validate_experiment_components_rejects_invalid_components(
    write_yaml: Callable[[str, str], Path],
    yaml_overrides: dict[str, str],
    expected_msg: str,
) -> None:
    catalog = _validation_catalog()

    cfg_path = write_yaml("invalid.yaml", _experiment_yaml(**yaml_overrides))
    with pytest.raises(ConfigError, match=expected_msg):
        validate_experiment_components(load_config(cfg_path), catalog)


def test_validate_experiment_components_honors_registry_injected_params(
    write_yaml: Callable[[str, str], Path],
) -> None:
    class _CustomHead:
        def __init__(self, custom_ctx: int, hidden: int = 16) -> None:
            self.custom_ctx = custom_ctx
            self.hidden = hidden

    catalog = _validation_catalog()
    catalog.registry(Category.HEADS, injected_params=("custom_ctx",)).register("custom")(_CustomHead)

    yaml_text = _experiment_yaml().replace(
        "    loss: {",
        "    head: { _target_: custom, hidden: 32 }\n    loss: {",
    )
    validate_experiment_components(load_config(write_yaml("custom_head.yaml", yaml_text)), catalog)


@pytest.mark.parametrize("drop_last", ["false", 1, None])
def test_loader_rejects_non_boolean_drop_last(drop_last: object) -> None:
    with pytest.raises(ValidationError, match="drop_last"):
        LoaderConfig.model_validate({"drop_last": drop_last})


def test_loader_and_training_configs_forward_extra_kwargs_and_refuse_reserved_keys() -> None:
    assert LoaderConfig().dataloader_kwargs()["drop_last"] is False
    loader = LoaderConfig.model_validate(
        {"batch_size": 16, "drop_last": True, "prefetch_factor": 2, "persistent_workers": True},
    )
    assert loader.drop_last is True
    assert loader.params() == {"prefetch_factor": 2, "persistent_workers": True}
    assert loader.dataloader_kwargs() == {
        "batch_size": 16,
        "num_workers": 4,
        "pin_memory": True,
        "drop_last": True,
        "prefetch_factor": 2,
        "persistent_workers": True,
    }

    training = TrainingConfig.model_validate(
        {
            "optimizer": {"_target_": "AdamW"},
            "precision": "bf16-mixed",
            "accelerator": "gpu",
            "gradient_clip_val": 1.0,
            "limit_train_batches": 0.5,
            "enable_progress_bar": True,
        },
    )
    assert training.params() == {
        "precision": "bf16-mixed",
        "accelerator": "gpu",
        "gradient_clip_val": 1.0,
        "limit_train_batches": 0.5,
        "enable_progress_bar": True,
    }
    assert training.trainer_kwargs()["precision"] == "bf16-mixed"
    assert training.trainer_kwargs()["gradient_clip_val"] == 1.0
    assert training.trainer_kwargs()["enable_progress_bar"] is True
    assert training.trainer_kwargs()["enable_model_summary"] is False

    with pytest.raises(ValidationError, match="shuffle"):
        LoaderConfig.model_validate({"shuffle": True})
    with pytest.raises(ValidationError, match="callbacks"):
        TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW"}, "callbacks": []})
    with pytest.raises(ValidationError, match="default_root_dir"):
        TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW"}, "default_root_dir": "out"})


@pytest.mark.parametrize("valid_cap", [None, 1, 64, 0.25, 1.0])
def test_data_config_accepts_int_and_fraction_max_samples(valid_cap: int | float | None) -> None:
    cfg = DataConfig.model_validate(
        {
            "source": {"_target_": "table", "path": "train.csv"},
            "inputs": {"image": {"_target_": "image", "column": "img"}},
            "max_samples": valid_cap,
        },
    )
    assert cfg.max_samples == valid_cap


@pytest.mark.parametrize("bad_cap", [0, -1, 0.0, -0.2, 1.5, float("nan"), True, False])
def test_data_config_rejects_invalid_max_samples(bad_cap: object) -> None:
    with pytest.raises(ValidationError):
        DataConfig.model_validate(
            {
                "source": {"_target_": "table", "path": "train.csv"},
                "inputs": {"image": {"_target_": "image", "column": "img"}},
                "max_samples": bad_cap,
            },
        )


@pytest.mark.parametrize("weight", [True, -1, float("nan"), float("inf")])
def test_task_config_rejects_invalid_loss_weight(weight: object) -> None:
    with pytest.raises(ValidationError, match="weight"):
        TaskConfig.model_validate({"_target_": "classification", "weight": weight})


def test_task_config_parses_single_and_flat_multi_loss_with_loss_weight() -> None:
    single = TaskConfig.model_validate({"_target_": "classification", "loss": {"_target_": "focal", "gamma": 2.0}})
    assert isinstance(single.loss, ComponentConfig)
    assert single.loss.target == "focal"

    multi = TaskConfig.model_validate(
        {
            "_target_": "segmentation",
            "loss": {
                "ce": {"_target_": "CrossEntropyLoss", "weight": [0.2, 1.0], "loss_weight": 0.4},
                "dice": {"_target_": "dice"},
            },
        },
    )
    assert isinstance(multi.loss, dict)
    assert multi.loss["ce"].loss_weight == 0.4
    assert multi.loss["ce"].params() == {"weight": [0.2, 1.0]}
    assert multi.loss["dice"].loss_weight == 1.0

    with pytest.raises(ValidationError, match="empty"):
        TaskConfig.model_validate({"_target_": "segmentation", "loss": {}})
    with pytest.raises(ValidationError):
        TaskConfig.model_validate(
            {"_target_": "segmentation", "loss": {"ce": {"_target_": "CrossEntropyLoss", "loss_weight": 0.0}}},
        )


def test_task_config_parses_metric_view_and_excludes_it_from_params() -> None:
    task = TaskConfig.model_validate(
        {
            "_target_": "binned_regression",
            "num_bins": 21,
            "metrics": {
                "mae": {"_target_": "MeanAbsoluteError"},
                "acc": {"_target_": "MulticlassAccuracy", "average": "micro", "view": "bins"},
            },
        },
    )
    assert task.metrics["mae"].view is None
    assert task.metrics["mae"].params() == {}
    assert task.metrics["acc"].view == "bins"
    assert task.metrics["acc"].params() == {"average": "micro"}

    with pytest.raises(ValidationError, match="view"):
        TaskConfig.model_validate(
            {"_target_": "binned_regression", "metrics": {"acc": {"_target_": "MulticlassAccuracy", "view": "   "}}},
        )


@pytest.mark.parametrize("inputs", ["", " ", [], b"ab", {"a", "b"}, {"a": 1, "b": 2}, ["a", " "], ["a", "a"], ["a", 3]])
def test_model_inputs_require_distinct_ordered_nonblank_keys(inputs: object) -> None:
    with pytest.raises(ValidationError, match="inputs"):
        ModelConfig.model_validate({"_target_": "timm", "inputs": inputs})


@pytest.mark.parametrize("inputs", [None, "right", ["right"], ["right", "left"]])
def test_model_inputs_preserve_yaml_order_and_do_not_reach_constructor(inputs: str | list[str] | None) -> None:
    model = ModelConfig.model_validate({"_target_": "timm", "inputs": inputs, "model_name": "resnet18"})
    assert model.model_dump(mode="json")["inputs"] == inputs
    assert model.params() == {"model_name": "resnet18"}


@pytest.mark.parametrize("key, value", [("input_name", "left"), ("input_names", ["left", "right"])])
def test_model_rejects_removed_input_keys_with_migration_hint(key: str, value: str | list[str]) -> None:
    with pytest.raises(ValidationError, match=rf"model\.{key}\b.*model\.inputs"):
        ModelConfig.model_validate({"_target_": "timm", key: value})

    model = ModelConfig(target="timm", inputs="photo", model_name="resnet18")
    with pytest.raises(ValidationError, match=rf"model\.{key}\b.*model\.inputs"):
        setattr(model, key, value)
    assert model.inputs == "photo"
    assert model.params() == {"model_name": "resnet18"}
