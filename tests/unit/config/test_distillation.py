"""Distillation declarations, inheritance and training-only signature checks."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import (
    ComponentConfig,
    DistillationConfig,
    DistillationTermConfig,
    TeacherConfig,
    TensorSourceConfig,
    format_config_yaml,
    load_config,
    validate_distillation_components,
    validate_experiment_components,
)
from mlfw.core import Category, ComponentCatalog, ConfigError

_EXPERIMENT = """
run: { name: student }
data:
  source: { _target_: table }
  inputs: { image: { _target_: image } }
model: { _target_: student }
tasks: { species: { _target_: binary_classification } }
training: { optimizer: { _target_: sgd } }
"""

_TEACHER = {"config": "runs/teacher/config.yaml", "checkpoint": "runs/teacher/best.ckpt"}
_TERM = {"student": {"task": "species"}, "loss": {"_target_": "logit_kl"}}


def test_distillation_round_trip_preserves_named_sources_and_constructor_kwargs(
    write_yaml: Callable[[str, str], Path],
) -> None:
    config = load_config(
        write_yaml(
            "student.yaml",
            _EXPERIMENT
            + """
distillation:
  teacher: { config: runs/teacher/config.yaml, checkpoint: runs/teacher/best.ckpt }
  terms:
    soft_labels:
      student: { task: species }
      loss: { _target_: logit_kl, temperature: 4.0 }
    hidden:
      student: { feature: embedding }
      teacher: { feature: " block.3 " }
      projection: { _target_: linear }
      loss: { _target_: mse }
      weight: 0.2
""",
        )
    )
    kd = config.distillation
    assert kd is not None
    assert kd.teacher.config == Path(_TEACHER["config"])
    assert kd.teacher.checkpoint == Path(_TEACHER["checkpoint"])
    soft = kd.terms["soft_labels"]
    assert soft.student == TensorSourceConfig(task="species")
    assert soft.teacher is None and soft.weight == 1.0 and soft.projection is None
    assert soft.loss.extra_kwargs() == {"temperature": 4.0}
    hidden = kd.terms["hidden"]
    assert hidden.student == TensorSourceConfig(feature="embedding")
    assert hidden.teacher is not None and hidden.teacher.feature == " block.3 "
    assert hidden.projection == ComponentConfig(target="linear")
    assert load_config(write_yaml("resolved.yaml", format_config_yaml(config))) == config


def test_source_change_requires_clearing_inherited_key_and_loss_override_only_resets_loss(
    write_yaml: Callable[[str, str], Path],
) -> None:
    write_yaml(
        "base.yaml",
        _EXPERIMENT
        + """
distillation:
  teacher: { model: { _target_: timm, model_name: resnet50, pretrained: true } }
  terms:
    match:
      student: { task: species }
      teacher: { feature: pooled }
      projection: { _target_: linear }
      loss: { _target_: huber, delta: 0.1 }
      weight: 0.5
""",
    )
    path = write_yaml(
        "derived.yaml",
        "extends: base.yaml\ndistillation: { terms: { match: { student: { feature: embedding } } } }",
    )
    with pytest.raises(ConfigError, match=r"distillation\.terms\.match\.student"):
        load_config(path)
    kd = load_config(
        path, ["distillation.terms.match.student.task=null", "distillation.terms.match.loss._target_=mse"]
    ).distillation
    assert kd is not None and kd.teacher.model is not None
    assert kd.teacher.model.extra_kwargs() == {"model_name": "resnet50", "pretrained": True}
    term = kd.terms["match"]
    assert term.student == TensorSourceConfig(feature="embedding")
    assert term.teacher == TensorSourceConfig(feature="pooled")
    assert term.loss == ComponentConfig(target="mse")
    assert term.projection == ComponentConfig(target="linear")
    assert term.weight == 0.5


@pytest.mark.parametrize(
    "teacher",
    [
        {},
        {"config": "teacher.yaml"},
        {"checkpoint": "best.ckpt"},
        {**_TEACHER, "model": {"_target_": "timm"}},
        {"model": {"_target_": "timm"}, "config": "teacher.yaml"},
        {**_TEACHER, "config": "  "},
        {**_TEACHER, "extra": True},
    ],
)
def test_teacher_requires_one_complete_source(teacher: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TeacherConfig.model_validate(teacher)


@pytest.mark.parametrize(
    "source",
    [
        {},
        "outputs.species",
        {"task": "species", "feature": "pooled"},
        {"feature": " "},
        {"task": ""},
        {"head_feature": {"task": "species", "name": "hidden"}},
    ],
)
def test_tensor_source_requires_exactly_one_complete_selector(source: object) -> None:
    with pytest.raises(ValidationError):
        TensorSourceConfig.model_validate(source)


@pytest.mark.parametrize("weight", [False, True, 0, -0.5, "1.0", float("nan"), float("inf")])
def test_distillation_weight_must_be_finite_and_positive(weight: object) -> None:
    with pytest.raises(ValidationError, match="weight"):
        DistillationTermConfig.model_validate({**_TERM, "weight": weight})


@pytest.mark.parametrize("name", [None, "", " ", "loss", "a.b", "a/b"])
def test_distillation_needs_named_terms(name: str | None) -> None:
    terms = {} if name is None else {name: _TERM}
    with pytest.raises(ValidationError, match="terms"):
        DistillationConfig.model_validate({"teacher": _TEACHER, "terms": terms})


def test_distillation_signatures_are_checked_only_on_request(write_yaml: Callable[[str, str], Path]) -> None:
    def loss(mode: str) -> None:
        raise AssertionError("Validation must not instantiate the loss.")

    def projection(in_features: int, out_features: int) -> None:
        raise AssertionError("Validation must not instantiate the projection.")

    catalog = ComponentCatalog()
    base = load_config(write_yaml("exp.yaml", _EXPERIMENT))
    validate_distillation_components(base, catalog)
    base.distillation = DistillationConfig.model_validate(
        {
            "teacher": _TEACHER,
            "terms": {
                "soft": _TERM,
                "features": {
                    "student": {"feature": "pooled"},
                    "loss": {"_target_": "mse"},
                    "projection": {"_target_": "linear"},
                },
            },
        }
    )
    validate_experiment_components(base, catalog, categories=[Category.LOSSES, Category.PROJECTIONS])
    with pytest.raises(ConfigError, match=r"distillation\.terms\.soft\.loss.*logit_kl"):
        validate_distillation_components(base, catalog)
    catalog.registry(Category.LOSSES).register("logit_kl")(loss)
    catalog.registry(Category.LOSSES).register("mse")(lambda: None)
    catalog.registry(Category.PROJECTIONS).register("linear")(projection)
    validate_distillation_components(base, catalog)


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ("distillation.terms.features.loss.mode=binary", "loss.mode"),
        ("distillation.terms.features.projection.in_features=4", "projection.in_features"),
        ("distillation.terms.features.projection.out_features=8", "projection.out_features"),
        ("distillation.teacher.model.adapter={_target_: lora}", "adapter"),
        ("distillation.teacher.model.projection={_target_: linear}", "projection"),
        ("distillation.teacher.model.unknown=true", "unknown"),
        ("tasks.distillation={_target_: classification}", "tasks.distillation"),
    ],
)
def test_distillation_rejects_reserved_or_unsupported_options(
    write_yaml: Callable[[str, str], Path], override: str, field: str
) -> None:
    catalog = ComponentCatalog()
    catalog.registry(Category.MODELS).register("backbone")(lambda: None)
    catalog.registry(Category.LOSSES).register("mse")(lambda: None)
    catalog.registry(Category.PROJECTIONS).register("linear")(lambda in_features, out_features: None)
    path = write_yaml(
        "inline.yaml",
        _EXPERIMENT
        + """
distillation:
  teacher: { model: { _target_: backbone } }
  terms:
    features:
      student: { feature: embedding }
      projection: { _target_: linear }
      loss: { _target_: mse }
""",
    )
    with pytest.raises(ConfigError) as error:
        validate_distillation_components(load_config(path, [override]), catalog)
    assert field in str(error.value)
