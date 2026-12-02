"""Unit tests for the unified Registry and ComponentCatalog."""

import pytest
from pydantic import BaseModel

from src.core import ComponentCatalog, Registry, RegistryError


class _DummyConfig(BaseModel):
    lr: float = 1e-3


def test_registry_register_direct_and_decorator() -> None:
    reg: Registry[str] = Registry("optimizers")

    def build_sgd(cfg: _DummyConfig) -> str:
        return f"sgd:{cfg.lr}"

    reg.register("sgd", _DummyConfig, factory=build_sgd, description="SGD optimizer")

    @reg.register("adamw", _DummyConfig, description="AdamW optimizer")
    def build_adamw(cfg: _DummyConfig) -> str:
        return f"adamw:{cfg.lr}"

    assert reg.names() == ["adamw", "sgd"]
    entry = reg.get("sgd")
    assert entry.description == "SGD optimizer"
    assert entry.factory(_DummyConfig(lr=0.1)) == "sgd:0.1"
    assert [item.name for item in reg.list_entries()] == ["adamw", "sgd"]


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_registry_rejects_empty_name(bad_name: str) -> None:
    reg: Registry[object] = Registry("losses")
    with pytest.raises(RegistryError, match="cannot be empty"):
        reg.register(bad_name, _DummyConfig, factory=lambda cfg: cfg)


def test_registry_rejects_duplicate_and_missing_names() -> None:
    reg: Registry[object] = Registry("losses")
    reg.register("ce", _DummyConfig, factory=lambda cfg: cfg)

    with pytest.raises(RegistryError, match="already registered"):
        reg.register("ce", _DummyConfig, factory=lambda cfg: cfg)

    with pytest.raises(RegistryError, match="Available: ce"):
        reg.get("focal")


def test_component_catalog_manages_isolated_categories() -> None:
    catalog = ComponentCatalog()
    losses = catalog.get_registry("losses")
    losses.register("ce", _DummyConfig, factory=lambda cfg: cfg)

    assert catalog.get_registry("losses") is losses
    assert catalog.categories() == ["losses"]

    catalog.clear()
    assert catalog.categories() == []
