"""Unit tests for ComponentConfig, signature-validated instantiate, and type coercers."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import ValidationError

from mlfw.config import ComponentConfig, inspect_callable, instantiate, validate_component
from mlfw.core import ConfigError, Registry


@dataclass
class _DummyOptimizer:
    lr: float = 1e-3
    momentum: float = 0.9


@dataclass
class _AcceptsDict:
    lr: float = 1e-3
    schedule: dict[str, object] | None = None


@dataclass
class _NeedsPath:
    location: Path


@dataclass
class _NeedsValue:
    value: int


@dataclass
class _NeedsPathList:
    locations: list[Path]


def _positional_only(value: int, /) -> int:
    return value


def _reject_path(value: object) -> Path:
    raise ValueError(f"Cannot convert {value!r} to a path")


_NOT_CALLABLE = 42


@pytest.fixture
def optimizer_registry() -> Registry[object]:
    reg: Registry[object] = Registry("optimizers")
    reg.register("sgd")(_DummyOptimizer)
    reg.register("with_dict")(_AcceptsDict)
    return reg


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


def test_instantiate_builds_registered_component(optimizer_registry: Registry[object]) -> None:
    built = instantiate(ComponentConfig(target="sgd", lr=0.1), optimizer_registry)
    assert built == _DummyOptimizer(lr=0.1, momentum=0.9)


def test_instantiate_builds_dotted_target_component() -> None:
    built = instantiate(ComponentConfig(target=f"{__name__}._DummyOptimizer", lr=0.02))
    assert built == _DummyOptimizer(lr=0.02, momentum=0.9)


def test_instantiate_preserves_plain_dict_parameters(optimizer_registry: Registry[object]) -> None:
    built = instantiate(
        ComponentConfig(target="with_dict", lr=0.01, schedule={"type": "cosine", "T_max": 10}),
        optimizer_registry,
    )
    assert built == _AcceptsDict(lr=0.01, schedule={"type": "cosine", "T_max": 10})


def test_instantiate_rejects_unknown_parameter(optimizer_registry: Registry[object]) -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="sgd", typo_param=123), optimizer_registry)


def test_instantiate_rejects_invalid_nested_component(optimizer_registry: Registry[object]) -> None:
    with pytest.raises(ConfigError, match="Invalid nested component config"):
        instantiate(ComponentConfig(target="sgd", lr={"_target_": ""}), optimizer_registry)


def test_instantiate_rejects_framework_kwarg_collision(optimizer_registry: Registry[object]) -> None:
    with pytest.raises(ConfigError, match="conflicting framework-injected parameter"):
        instantiate(ComponentConfig(target="sgd", lr=0.1), optimizer_registry, lr=0.2)


def test_instantiate_applies_injected_type_coercers() -> None:
    built = instantiate(
        ComponentConfig(target=f"{__name__}._NeedsPath", location="data/birds.csv"),
        coercers={Path: Path},
    )
    assert built == _NeedsPath(location=Path("data/birds.csv"))


def test_coercion_requires_one_unambiguous_non_null_type() -> None:
    @dataclass
    class Paths:
        source: str | Path
        destination: Annotated[Path | None, "optional"]

    registry = Registry[Paths]("paths")
    registry.register("copy")(Paths)
    config = ComponentConfig(target="copy", source="raw", destination="processed")
    assert instantiate(config, registry, coercers={Path: Path}) == Paths("raw", Path("processed"))


def test_instantiate_context_passes_only_accepted_parameters(optimizer_registry: Registry[object]) -> None:
    built = instantiate(
        ComponentConfig(target="sgd", lr=0.05),
        optimizer_registry,
        context={"momentum": 0.8, "unused_context_arg": "ignored"},
    )
    assert built == _DummyOptimizer(lr=0.05, momentum=0.8)


def test_instantiate_context_rejects_collision_with_yaml_param(
    optimizer_registry: Registry[object],
) -> None:
    with pytest.raises(ConfigError, match="conflicting framework-injected parameter"):
        instantiate(ComponentConfig(target="sgd", lr=0.05), optimizer_registry, context={"lr": 0.1})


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


def test_validate_component_rejects_short_target_without_registry() -> None:
    with pytest.raises(ConfigError, match="where no registry is bound"):
        validate_component(ComponentConfig(target="missing"), section="model.backbone")


def test_validate_component_checks_required_arguments() -> None:
    config = ComponentConfig(target=f"{__name__}._NeedsValue")
    with pytest.raises(ConfigError, match=r"missing required.*value"):
        validate_component(config, section="tasks.value")


def test_validate_component_accepts_injected_required_arguments() -> None:
    config = ComponentConfig(target=f"{__name__}._NeedsValue")
    validate_component(config, injected={"value"})


def test_validate_component_still_rejects_unknown_arguments_with_injected_context() -> None:
    config = ComponentConfig(target=f"{__name__}._NeedsValue", typo=1)
    with pytest.raises(ConfigError, match=r"does not accept.*typo"):
        validate_component(config, injected={"value"})


def test_validate_component_rejects_required_positional_only_arguments() -> None:
    config = ComponentConfig(target=f"{__name__}._positional_only", value=1)
    with pytest.raises(ConfigError, match="positional-only"):
        validate_component(config)


def test_instantiate_does_not_coerce_generic_container_as_scalar() -> None:
    built = instantiate(
        ComponentConfig(target=f"{__name__}._NeedsPathList", locations=["train", "val"]),
        coercers={Path: Path},
    )
    assert built.locations == ["train", "val"]


def test_instantiate_wraps_coercer_errors_with_component_and_parameter() -> None:
    with pytest.raises(ConfigError, match=r"location.*_NeedsPath") as error:
        instantiate(
            ComponentConfig(target=f"{__name__}._NeedsPath", location="data/birds.csv"),
            coercers={Path: _reject_path},
        )
    assert isinstance(error.value.__cause__, ValueError)


def _make_path_pair(location: Path, tag: str = "default") -> tuple[Path, str]:
    """Create a path and tag pair."""
    return location, tag


def test_inspect_and_instantiate_unwrap_functools_partial() -> None:
    factory = partial(_make_path_pair, tag="fixed")
    reg: Registry[tuple[Path, str]] = Registry("paths")
    reg.register("pair")(factory)

    summary = inspect_callable(factory)
    assert summary.description == "Create a path and tag pair."

    built = instantiate(ComponentConfig(target="pair", location="data/a.csv"), reg, coercers={Path: Path})
    assert built == (Path("data/a.csv"), "fixed")
