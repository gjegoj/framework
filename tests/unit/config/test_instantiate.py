"""Unit tests for ComponentConfig, signature-validated instantiate, and type coercers."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import ComponentConfig, instantiate, instantiate_with_context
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


def test_instantiate_with_context_passes_only_accepted_parameters(optimizer_registry: Registry[object]) -> None:
    built = instantiate_with_context(
        ComponentConfig(target="sgd", lr=0.05),
        optimizer_registry,
        momentum=0.8,
        unused_context_arg="ignored",
    )
    assert built == _DummyOptimizer(lr=0.05, momentum=0.8)


def test_instantiate_with_context_rejects_collision_with_yaml_param(
    optimizer_registry: Registry[object],
) -> None:
    with pytest.raises(ConfigError, match="conflicting framework-injected parameter"):
        instantiate_with_context(ComponentConfig(target="sgd", lr=0.05), optimizer_registry, lr=0.1)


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
