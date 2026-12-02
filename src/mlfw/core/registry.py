"""Lightweight decorator registry with optional external module fallbacks."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import Any

from mlfw.core.errors import RegistryError

type TypeCoercer = Callable[[Any], Any]


def _normalize_modules(modules: str | Sequence[str]) -> list[str]:
    items = [modules] if isinstance(modules, str) else list(modules)
    return list(dict.fromkeys(items))


class Registry[T]:
    """Maps short names to classes/callables, with optional fallback module lookup."""

    def __init__(
        self,
        category: str,
        *,
        fallback_modules: str | Sequence[str] = (),
        fallback_filter: Callable[[Any], bool] | None = None,
    ) -> None:
        self.category = category
        self._entries: dict[str, Callable[..., T]] = {}
        self._fallback_modules: list[str] = _normalize_modules(fallback_modules)
        self._fallback_filter = fallback_filter

    @property
    def fallback_modules(self) -> tuple[str, ...]:
        """Module paths searched when a name is not explicitly registered."""
        return tuple(self._fallback_modules)

    def add_fallback_modules(self, modules: str | Sequence[str]) -> None:
        """Append fallback module paths idempotently."""
        for mod in _normalize_modules(modules):
            if mod not in self._fallback_modules:
                self._fallback_modules.append(mod)

    def set_fallback_filter(self, predicate: Callable[[Any], bool] | None) -> None:
        """Set or replace the predicate filtering fallback-resolved callables."""
        self._fallback_filter = predicate

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Return a class/callable decorator registering under `name`."""
        cleaned = name.strip()
        if not cleaned:
            raise RegistryError(f"Component name in '{self.category}' cannot be empty.")

        def decorator(target: Callable[..., T]) -> Callable[..., T]:
            if cleaned in self._entries and self._entries[cleaned] is not target:
                raise RegistryError(f"Component '{cleaned}' is already registered in '{self.category}'.")
            self._entries[cleaned] = target
            return target

        return decorator

    def get(self, name: str) -> Callable[..., T]:
        """Resolve `name` from registered entries first, then from fallback_modules."""
        cleaned = name.strip()
        if not cleaned:
            raise RegistryError(f"Component name in '{self.category}' cannot be empty.")

        if cleaned in self._entries:
            return self._entries[cleaned]

        if not cleaned.startswith("_"):
            for mod_name in self._fallback_modules:
                try:
                    module = importlib.import_module(mod_name)
                except ModuleNotFoundError as exc:
                    if exc.name is not None and (mod_name == exc.name or mod_name.startswith(f"{exc.name}.")):
                        continue
                    raise
                candidate = getattr(module, cleaned, None)
                if callable(candidate) and (self._fallback_filter is None or self._fallback_filter(candidate)):
                    return candidate  # type: ignore[no-any-return]

        registered = ", ".join(sorted(self._entries)) or "<none>"
        fallbacks = f" (fallbacks: {', '.join(self._fallback_modules)})" if self._fallback_modules else ""
        raise RegistryError(
            f"Unknown component '{cleaned}' in '{self.category}'. Registered: {registered}{fallbacks}",
        )

    def names(self) -> list[str]:
        """Return explicitly registered names sorted alphabetically."""
        return sorted(self._entries)

    def entries(self) -> dict[str, Callable[..., T]]:
        """Return a sorted copy of explicitly registered name -> callable mappings."""
        return {name: self._entries[name] for name in sorted(self._entries)}

    def clear(self) -> None:
        """Clear explicitly registered entries."""
        self._entries.clear()


class ComponentCatalog:
    """Central catalog grouping per-category registries and YAML type coercers."""

    def __init__(self) -> None:
        self._registries: dict[str, Registry[Any]] = {}
        self._type_coercers: dict[type, TypeCoercer] = {}

    def registry(
        self,
        category: str,
        *,
        fallback_modules: str | Sequence[str] = (),
        fallback_filter: Callable[[Any], bool] | None = None,
    ) -> Registry[Any]:
        """Get or create a category registry, attaching any fallback modules or filter."""
        if category not in self._registries:
            self._registries[category] = Registry(
                category,
                fallback_modules=fallback_modules,
                fallback_filter=fallback_filter,
            )
        else:
            if fallback_modules:
                self._registries[category].add_fallback_modules(fallback_modules)
            if fallback_filter is not None:
                self._registries[category].set_fallback_filter(fallback_filter)
        return self._registries[category]

    def register_type_coercer(self, target_type: type, coercer: TypeCoercer) -> None:
        """Register a YAML-value converter for constructor parameters annotated with `target_type`."""
        self._type_coercers[target_type] = coercer

    def type_coercers(self) -> dict[type, TypeCoercer]:
        """Return a snapshot of registered parameter type coercers."""
        return dict(self._type_coercers)

    def categories(self) -> list[str]:
        """Return all known category names sorted alphabetically."""
        return sorted(self._registries)

    def clear(self) -> None:
        """Remove all category registries and type coercers (useful in isolated tests)."""
        self._registries.clear()
        self._type_coercers.clear()


CATALOG = ComponentCatalog()
