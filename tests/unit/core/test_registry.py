"""Unit tests for decorator-based Registry, fallback modules, and ComponentCatalog."""

import math
from pathlib import Path

import pytest

from mlfw.core import ComponentCatalog, Registry, RegistryError


def test_registry_decorator_and_alias_registration() -> None:
    reg: Registry[object] = Registry("optimizers")

    @reg.register("sgd")
    class _SGD:
        def __init__(self, lr: float = 0.01) -> None:
            self.lr = lr

    reg.register("sgd_alias")(_SGD)

    assert reg.names() == ["sgd", "sgd_alias"]
    built = reg.get("sgd")(lr=0.1)
    assert isinstance(built, _SGD)
    assert built.lr == 0.1
    assert set(reg.entries().keys()) == {"sgd", "sgd_alias"}


@pytest.mark.parametrize("lookup_name", ["custom_loss", "  custom_loss  ", "\tcustom_loss\n"])
def test_registry_get_strips_whitespace(lookup_name: str) -> None:
    reg: Registry[object] = Registry("losses")

    @reg.register("  custom_loss  ")
    class _CustomLoss:
        pass

    assert reg.get(lookup_name) is _CustomLoss


@pytest.mark.parametrize("bad_name", ["", "   ", "\t\n"])
def test_registry_rejects_empty_name_on_register_and_get(bad_name: str) -> None:
    reg: Registry[object] = Registry("losses")

    with pytest.raises(RegistryError, match="cannot be empty"):
        reg.register(bad_name)
    with pytest.raises(RegistryError, match="cannot be empty"):
        reg.get(bad_name)


def test_registry_rejects_duplicate_registration_for_different_targets() -> None:
    reg: Registry[object] = Registry("losses")
    reg.register("ce")(lambda: 1)

    with pytest.raises(RegistryError, match="already registered"):
        reg.register("ce")(lambda: 2)


def test_registry_resolves_fallback_and_skips_missing_optional_module() -> None:
    reg: Registry[float] = Registry("math_ops", fallback_modules=("not_installed_extra_pkg", "math"))
    assert reg.names() == []
    assert reg.fallback_modules == ("not_installed_extra_pkg", "math")

    sqrt_fn = reg.get("sqrt")
    assert sqrt_fn is math.sqrt
    assert sqrt_fn(16) == 4.0

    with pytest.raises(RegistryError, match=r"fallbacks: not_installed_extra_pkg, math"):
        reg.get("NotARealMathFunction")


def test_registry_propagates_internal_module_not_found_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken_mod = tmp_path / "broken_fallback_mod.py"
    broken_mod.write_text("import nonexistent_inner_pkg_xyz\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    reg: Registry[object] = Registry("broken", fallback_modules=("broken_fallback_mod",))
    with pytest.raises(ModuleNotFoundError, match="nonexistent_inner_pkg_xyz"):
        reg.get("Anything")


def test_component_catalog_manages_registries_coercers_and_clear() -> None:
    catalog = ComponentCatalog()
    reg = catalog.registry("transforms")
    catalog.registry("transforms", fallback_modules="albumentations")

    assert catalog.registry("transforms") is reg
    assert reg.fallback_modules == ("albumentations",)
    assert catalog.categories() == ["transforms"]

    catalog.register_type_coercer(Path, Path)
    assert catalog.type_coercers() == {Path: Path}

    catalog.clear()
    assert catalog.categories() == []
    assert catalog.type_coercers() == {}


def test_registry_tracks_injected_params_idempotently() -> None:
    catalog = ComponentCatalog()
    reg = catalog.registry("heads", injected_params=("in_features",))
    catalog.registry("heads", injected_params=("out_features", "in_features"))

    assert reg.injected_params == frozenset({"in_features", "out_features"})
