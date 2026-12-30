"""Unit tests for ExperimentConfig validation, component checks, and JSON Schema generation."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import (
    BatchTransformConfig,
    CacheConfig,
    ComponentConfig,
    DataConfig,
    ExperimentConfig,
    HeadConfig,
    LoaderConfig,
    LossTermConfig,
    ModelConfig,
    SchedulerConfig,
    TaskConfig,
    TrainingConfig,
    load_config,
    validate_experiment_components,
)
from mlfw.core import Category, ComponentCatalog, ConfigError, Stage


def test_extra_kwargs_exclude_fields_managed_by_the_schema() -> None:
    head = HeadConfig(target="linear", in_features=32, bias=False)
    term = LossTermConfig(target="cross_entropy", loss_weight=0.5, weight=[1.0, 2.0])
    assert head.extra_kwargs() == {"bias": False}
    assert term.extra_kwargs() == {"weight": [1.0, 2.0]}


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
    loss: str = f"{{ _target_: {__name__}._StubComponent, schedule: {{ type: cosine }} }}",
    transforms: str = "",
    scheduler: str = "",
) -> str:
    transforms_block = f"transforms:\n{transforms}\n" if transforms else ""
    scheduler_line = f"\n  scheduler: {scheduler}" if scheduler else ""
    return f"""
run:
  name: test-exp
data:
  source: {{ _target_: table, path: train.csv }}
  split: {{ _target_: random }}
  inputs: {{ image: {{ _target_: image, column: image_path }} }}
{transforms_block}model: {backbone}
tasks:
  y:
    _target_: classification
    target_encoder: {{ _target_: label, column: label }}
    loss: {loss}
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


@pytest.mark.parametrize(
    "override",
    [
        "run.seed=true",
        "data.loader.batch_size=true",
        "data.loader.num_workers='4'",
        "data.loader.pin_memory=1",
        "training.max_epochs=true",
        "tasks.y.lr=true",
        "tasks.y.lr=.inf",
    ],
)
def test_yaml_rejects_implicit_conversions(write_yaml: Callable[[str, str], Path], override: str) -> None:
    path = write_yaml("invalid.yaml", _experiment_yaml())
    with pytest.raises(ConfigError) as error:
        load_config(path, [override])
    assert override.partition("=")[0] in str(error.value)


@pytest.mark.parametrize("component", ["model", "loss"])
def test_yaml_requires_underscored_selector(write_yaml: Callable[[str, str], Path], component: str) -> None:
    yaml = _experiment_yaml().replace(f"{component}: {{ _target_:", f"{component}: {{ target:")
    with pytest.raises(ConfigError, match="_target_"):
        load_config(write_yaml("invalid.yaml", yaml))


def test_target_is_a_valid_loss_term_name_and_python_configs_round_trip(write_yaml: Callable[[str, str], Path]) -> None:
    yaml = _experiment_yaml(loss="{target: {_target_: mse}, aux: {_target_: l1}}")
    config = load_config(write_yaml("loss.yaml", yaml))
    loss = config.tasks["y"].loss
    assert isinstance(loss, dict)
    assert {name: term.target for name, term in loss.items()} == {"target": "mse", "aux": "l1"}
    assert ExperimentConfig.model_validate(config.model_dump()) == config


@pytest.mark.parametrize(("interval", "frequency"), [("epoch", 2), ("step", 1)])
def test_scheduler_config_accepts_valid_intervals(interval: str, frequency: int) -> None:
    cfg = SchedulerConfig.model_validate(
        {
            "_target_": "CosineAnnealingLR",
            "T_max": 10,
            "interval": interval,
            "frequency": frequency,
            "monitor": "val/loss",
        },
    )
    assert cfg.interval == interval
    assert cfg.frequency == frequency
    assert cfg.monitor == "val/loss"
    assert cfg.extra_kwargs() == {"T_max": 10}


def test_scheduler_config_defaults_and_training_scheduler_opt_in() -> None:
    cfg = SchedulerConfig.model_validate({"_target_": "CosineAnnealingLR"})
    assert cfg.interval == "epoch"
    assert cfg.frequency == 1
    assert cfg.monitor is None
    assert TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW"}}).scheduler is None
    assert TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW"}, "scheduler": None}).scheduler is None


@pytest.mark.parametrize("bad_frequency", [0, -1, True, False, 1.5, "2"])
def test_scheduler_config_rejects_invalid_frequency(bad_frequency: object) -> None:
    with pytest.raises(ValidationError, match="frequency"):
        SchedulerConfig.model_validate({"_target_": "StepLR", "step_size": 1, "frequency": bad_frequency})


@pytest.mark.parametrize("bad_lr", [0.0, -0.01, float("nan"), float("inf"), True, False, "0.01"])
def test_task_config_rejects_invalid_lr(bad_lr: object) -> None:
    with pytest.raises(ValidationError, match="lr"):
        TaskConfig.model_validate({"_target_": "classification", "lr": bad_lr})


def test_task_config_accepts_positive_lr() -> None:
    task = TaskConfig.model_validate({"_target_": "classification", "lr": 1e-3})
    assert task.lr == pytest.approx(1e-3)
    assert "lr" not in task.extra_kwargs()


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
run: { name: target-encoder }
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
    assert config.data.split.extra_kwargs()["column"] == "breed"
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
    assert loader.extra_kwargs() == {"prefetch_factor": 2, "persistent_workers": True}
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
    assert training.extra_kwargs() == {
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
    assert multi.loss["ce"].extra_kwargs() == {"weight": [0.2, 1.0]}
    assert multi.loss["dice"].loss_weight == 1.0

    with pytest.raises(ValidationError, match="empty"):
        TaskConfig.model_validate({"_target_": "segmentation", "loss": {}})


@pytest.mark.parametrize("weight", [0.0, -0.1, True, "0.4"])
def test_task_config_rejects_invalid_loss_term_weight(weight: object) -> None:
    with pytest.raises(ValidationError, match="loss_weight"):
        TaskConfig.model_validate(
            {"_target_": "segmentation", "loss": {"ce": {"_target_": "CrossEntropyLoss", "loss_weight": weight}}},
        )


def test_task_config_allows_zero_loss_weight_when_another_term_is_positive() -> None:
    task = TaskConfig.model_validate(
        {
            "_target_": "segmentation",
            "loss": {
                "ce": {"_target_": "CrossEntropyLoss", "loss_weight": 1.0},
                "dice": {"_target_": "dice", "loss_weight": 0.0},
            },
        },
    )
    assert isinstance(task.loss, dict)
    assert task.loss["dice"].loss_weight == 0.0


def test_task_config_parses_metric_view_and_excludes_it_from_extra_kwargs() -> None:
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
    assert task.metrics["mae"].extra_kwargs() == {}
    assert task.metrics["acc"].view == "bins"
    assert task.metrics["acc"].extra_kwargs() == {"average": "micro"}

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
    assert model.extra_kwargs() == {"model_name": "resnet18"}


@pytest.mark.parametrize("key, value", [("input_name", "left"), ("input_names", ["left", "right"])])
def test_model_rejects_removed_input_keys_with_migration_hint(key: str, value: str | list[str]) -> None:
    with pytest.raises(ValidationError, match=rf"model\.{key}\b.*model\.inputs"):
        ModelConfig.model_validate({"_target_": "timm", key: value})

    model = ModelConfig(target="timm", inputs="photo", model_name="resnet18")
    with pytest.raises(ValidationError, match=rf"model\.{key}\b.*model\.inputs"):
        setattr(model, key, value)
    assert model.inputs == "photo"
    assert model.extra_kwargs() == {"model_name": "resnet18"}


def test_scheduler_config_rejects_step_frequency_above_one() -> None:
    epoch_sched = SchedulerConfig.model_validate({"_target_": "StepLR", "interval": "epoch", "frequency": 2})
    assert epoch_sched.frequency == 2

    with pytest.raises(ValidationError, match="frequency"):
        SchedulerConfig.model_validate({"_target_": "StepLR", "interval": "step", "frequency": 2})


@pytest.mark.parametrize("until", [None, 1, 5, 0.25, 0.8])
def test_batch_transform_config_accepts_positive_int_or_open_fraction_and_hides_until(
    until: int | float | None,
) -> None:
    cfg = BatchTransformConfig.model_validate({"_target_": "MixUp", "alpha": 0.4, "until": until})
    assert cfg.until == until
    assert cfg.extra_kwargs() == {"alpha": 0.4}


@pytest.mark.parametrize("bad_until", [0, -1, 0.0, -0.5, 1.0, 1.5, float("nan"), float("inf"), True, False, "2"])
def test_batch_transform_config_rejects_invalid_until(bad_until: object) -> None:
    with pytest.raises(ValidationError, match="until"):
        BatchTransformConfig.model_validate({"_target_": "MixUp", "until": bad_until})


def test_validate_experiment_components_checks_transforms_batch_and_nested_targets(
    write_yaml: Callable[[str, str], Path],
) -> None:
    catalog = _validation_catalog()
    transforms_registry = catalog.registry(Category.TRANSFORMS)

    class _Mix:
        def __init__(self, alpha: float = 1.0) -> None:
            self.alpha = alpha

    class _OneOf:
        def __init__(self, transforms: list[object], p: float = 1.0) -> None:
            self.transforms = transforms
            self.p = p

    transforms_registry.register("MixUp")(_Mix)
    transforms_registry.register("BatchOneOf")(_OneOf)

    valid_yaml = (
        _experiment_yaml()
        + "transforms:\n"
        + "  batch:\n"
        + "    _target_: BatchOneOf\n"
        + "    until: 2\n"
        + "    transforms:\n"
        + "      - { _target_: MixUp, alpha: 0.4 }\n"
    )
    validate_experiment_components(load_config(write_yaml("valid_batch.yaml", valid_yaml)), catalog)

    invalid_yaml = _experiment_yaml() + "transforms:\n  batch: { _target_: MixUp, unknown_arg: 1 }\n"
    with pytest.raises(ConfigError, match=r"\[transforms\.batch\].*does not accept"):
        validate_experiment_components(load_config(write_yaml("bad_batch.yaml", invalid_yaml)), catalog)


def test_run_config_validates_checkpoint_allow_missing_resume_and_test() -> None:
    from mlfw.config.schema import RunConfig

    with pytest.raises(ValidationError, match="name"):
        RunConfig()  # type: ignore[call-arg]

    default = RunConfig(name="exp1")
    assert default.project == "default"
    assert default.name == "exp1"
    assert default.output_dir == Path("runs/default/exp1")
    assert default.checkpoint is None
    assert default.allow_missing == ()
    assert default.resume is None
    assert default.test is True

    named = RunConfig(project="pet", name="resnet18")
    assert named.output_dir == Path("runs/pet/resnet18")

    explicit_dir = RunConfig(project="pet", name="exp1", output_dir=Path("/tmp/custom"))
    assert explicit_dir.output_dir == Path("/tmp/custom")

    for bad_field in ("project", "name"):
        with pytest.raises(ValidationError, match="empty or whitespace"):
            RunConfig.model_validate({"name": "exp1", bad_field: "   "})

    warm = RunConfig.model_validate(
        {"name": "exp1", "checkpoint": "base.ckpt", "allow_missing": "heads.new_task", "test": False}
    )
    assert warm.checkpoint == Path("base.ckpt")
    assert warm.allow_missing == ("heads.new_task",)
    assert warm.test is False

    resumed = RunConfig.model_validate({"name": "exp1", "resume": "last.ckpt"})
    assert resumed.resume == Path("last.ckpt")

    with pytest.raises(ValidationError, match=r"either run\.checkpoint or run\.resume"):
        RunConfig.model_validate({"name": "exp1", "checkpoint": "a.ckpt", "resume": "b.ckpt"})
    with pytest.raises(ValidationError, match=r"run\.allow_missing requires run\.checkpoint"):
        RunConfig.model_validate({"name": "exp1", "allow_missing": ["heads.new_task"]})


def test_task_config_metrics_clears_inherited_entries_with_null(tmp_path: Path) -> None:
    assert TaskConfig.model_validate({"_target_": "classification", "metrics": None}).metrics == {}
    pruned = TaskConfig.model_validate(
        {
            "_target_": "classification",
            "metrics": {"acc": {"_target_": "MulticlassAccuracy"}, "f1": None},
        }
    )
    assert list(pruned.metrics) == ["acc"]

    base = tmp_path / "base.yaml"
    base.write_text(
        "run: {name: metrics-clear}\n"
        "data:\n"
        "  source: {_target_: table, path: data.csv}\n"
        "  inputs: {x: {_target_: raw, column: x}}\n"
        "model: {_target_: dummy}\n"
        "tasks:\n"
        "  old:\n"
        "    _target_: classification\n"
        "    target_encoder: {_target_: label, column: y, classes: [a, b]}\n"
        "    loss: {_target_: cross_entropy}\n"
        "    metrics: {acc: {_target_: MulticlassAccuracy}}\n"
        "    lr: 0.01\n"
        "training: {optimizer: {_target_: SGD, lr: 0.1}}\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        "extends: base.yaml\n"
        "tasks:\n"
        "  old:\n"
        "    weight: 0.0\n"
        "    target_encoder: {column: null}\n"
        "    loss: null\n"
        "    metrics: null\n"
        "    lr: null\n",
        encoding="utf-8",
    )
    loaded = load_config(child)
    assert loaded.tasks["old"].weight == 0.0
    assert loaded.tasks["old"].target_encoder is not None
    assert loaded.tasks["old"].target_encoder.extra_kwargs()["column"] is None
    assert loaded.tasks["old"].loss is None
    assert loaded.tasks["old"].metrics == {}
    assert loaded.tasks["old"].lr is None


def test_cache_config_defaults_and_strict_validation(tmp_path: Path) -> None:
    cfg = CacheConfig.model_validate({"mode": "decoded"})
    assert cfg.mode == "decoded"
    assert cfg.max_gib == 4.0
    assert cfg.workers == 8
    assert cfg.splits == (Stage.TRAIN, Stage.VAL)
    assert cfg.dir is None

    # Integer max_gib is accepted and custom dir is not created on validation.
    unused_dir = tmp_path / "never_created_cache"
    cfg_dir = CacheConfig.model_validate({"mode": "bytes", "max_gib": 2, "dir": f"  {unused_dir}  "})
    assert cfg_dir.dir == unused_dir
    assert not unused_dir.exists()

    invalid_cases: list[dict[str, object]] = [
        {},
        {"mode": "ram"},
        {"mode": "bytes", "extra": 1},
        {"mode": "bytes", "workers": True},
        {"mode": "bytes", "workers": 0},
        {"mode": "bytes", "max_gib": True},
        {"mode": "bytes", "max_gib": 0},
        {"mode": "bytes", "max_gib": -1.5},
        {"mode": "bytes", "max_gib": float("nan")},
        {"mode": "bytes", "max_gib": float("inf")},
        {"mode": "bytes", "splits": []},
        {"mode": "bytes", "splits": ["train", "train"]},
        {"mode": "bytes", "dir": ""},
        {"mode": "bytes", "dir": "   "},
        {"mode": "bytes", "dir": True},
        {"mode": "bytes", "dir": 123},
    ]
    for payload in invalid_cases:
        with pytest.raises(ValidationError):
            CacheConfig.model_validate(payload)


def test_cache_config_cli_override_and_null_disable(tmp_path: Path) -> None:
    unused_dir = tmp_path / "cache_dir"
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        "run: {name: cache-cfg}\n"
        "data:\n"
        "  source: {_target_: table, path: data.csv}\n"
        "  inputs: {x: {_target_: image, column: path}}\n"
        f"  cache: {{mode: bytes, max_gib: 2, dir: '{unused_dir}'}}\n"
        "model: {_target_: dummy}\n"
        "tasks:\n"
        "  cls:\n"
        "    _target_: classification\n"
        "    target_encoder: {_target_: label, column: y, classes: [a, b]}\n"
        "    loss: {_target_: cross_entropy}\n"
        "training: {optimizer: {_target_: SGD, lr: 0.1}}\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path, overrides=["data.cache={mode: decoded, max_gib: 3.5}"])
    assert loaded.data.cache is not None
    assert loaded.data.cache.mode == "decoded"
    assert loaded.data.cache.max_gib == 3.5
    assert not unused_dir.exists()

    disabled = load_config(cfg_path, overrides=["data.cache=null"])
    assert disabled.data.cache is None


def test_training_profiler_config_supports_shorthand_explicit_paths_and_validation(tmp_path: Path) -> None:
    from mlfw.config import ComponentConfig, ProfilerConfig, TrainingConfig, format_config_yaml

    default = TrainingConfig(optimizer=ComponentConfig(target="SGD", lr=0.1))
    assert default.profiler is None
    assert "profiler" not in default.trainer_kwargs()

    for kind in ("simple", "advanced", "pytorch"):
        shorthand = TrainingConfig.model_validate({"optimizer": {"_target_": "SGD"}, "profiler": kind})
        assert shorthand.profiler == ProfilerConfig(kind=kind, dirpath=None, filename="profile")
        assert "profiler" not in shorthand.trainer_kwargs()

    explicit = ProfilerConfig.model_validate(
        {
            "kind": "pytorch",
            "dirpath": str(tmp_path / "custom_prof"),
            "filename": "gpu_run",
            "with_stack": True,
            "row_limit": 50,
        }
    )
    assert explicit.kind == "pytorch"
    assert explicit.dirpath == tmp_path / "custom_prof"
    assert explicit.filename == "gpu_run"
    assert explicit.extra_kwargs() == {"with_stack": True, "row_limit": 50}

    nullable = ProfilerConfig.model_validate({"kind": "simple", "dirpath": None, "filename": None})
    assert nullable.dirpath is None
    assert nullable.filename is None

    for bad_training in (
        {"optimizer": {"_target_": "SGD"}, "profiler": ""},
        {"optimizer": {"_target_": "SGD"}, "profiler": "   "},
        {"optimizer": {"_target_": "SGD"}, "profiler": "unknown"},
    ):
        with pytest.raises(ValidationError):
            TrainingConfig.model_validate(bad_training)

    for bad_profiler in (
        {"kind": "bogus"},
        {"kind": "simple", "dirpath": ""},
        {"kind": "simple", "dirpath": "   "},
        {"kind": "simple", "filename": ""},
        {"kind": "simple", "filename": "   "},
    ):
        with pytest.raises(ValidationError):
            ProfilerConfig.model_validate(bad_profiler)

    cfg_path = tmp_path / "prof.yaml"
    cfg_path.write_text(
        "run: {name: prof-cfg}\n"
        "data:\n"
        "  source: {_target_: table, path: data.csv}\n"
        "  inputs: {x: {_target_: image, column: path}}\n"
        "model: {_target_: dummy}\n"
        "tasks:\n"
        "  cls:\n"
        "    _target_: classification\n"
        "    target_encoder: {_target_: label, column: y, classes: [a, b]}\n"
        "    loss: {_target_: cross_entropy}\n"
        "training: {optimizer: {_target_: SGD, lr: 0.1}, profiler: pytorch}\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.training.profiler == ProfilerConfig(kind="pytorch", dirpath=None, filename="profile")
    round_trip_path = tmp_path / "round_trip.yaml"
    round_trip_path.write_text(format_config_yaml(loaded), encoding="utf-8")
    reloaded = load_config(round_trip_path)
    assert reloaded.training.profiler == loaded.training.profiler


def test_training_config_train_metrics_validation_and_trainer_kwargs() -> None:
    cfg = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3))
    assert cfg.train_metrics is True
    assert "train_metrics" not in cfg.trainer_kwargs()

    disabled = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3), train_metrics=False)
    assert disabled.train_metrics is False
    assert "train_metrics" not in disabled.trainer_kwargs()

    with pytest.raises(ValidationError):
        TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW", "lr": 1e-3}, "train_metrics": "no"})


def test_training_config_compile_validation_and_trainer_kwargs() -> None:
    cfg = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3))
    assert cfg.compile is False
    assert "compile" not in cfg.trainer_kwargs()

    enabled = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3), compile=True)
    assert enabled.compile is True
    assert "compile" not in enabled.trainer_kwargs()

    with pytest.raises(ValidationError):
        TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW", "lr": 1e-3}, "compile": "yes"})
