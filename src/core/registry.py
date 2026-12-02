"""Unified component registry feeding config schemas, JSON Schema, and CLI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.core.errors import RegistryError


@dataclass(frozen=True, slots=True)
class RegistryEntry[T]:
    """Metadata and factory bound to a registered component name."""

    name: str
    config_model: type[BaseModel]
    factory: Callable[..., T]
    description: str = ""


class Registry[T]:
    """Typed name -> entry registry for one component category."""

    def __init__(self, category: str) -> None:
        self.category = category
        self._entries: dict[str, RegistryEntry[T]] = {}

    def register(
        self,
        name: str,
        config_model: type[BaseModel],
        factory: Callable[..., T] | None = None,
        description: str = "",
    ) -> Callable[..., Any]:
        """Register a factory directly or return a decorator when factory is omitted."""
        if not name or not name.strip():
            raise RegistryError(f"Component name in category '{self.category}' cannot be empty.")

        def _attach(target_factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._entries:
                raise RegistryError(f"Component '{name}' is already registered in '{self.category}'.")
            self._entries[name] = RegistryEntry(
                name=name,
                config_model=config_model,
                factory=target_factory,
                description=description.strip(),
            )
            return target_factory

        if factory is not None:
            return _attach(factory)
        return _attach

    def get(self, name: str) -> RegistryEntry[T]:
        """Look up a component entry by registered name."""
        if name not in self._entries:
            available = ", ".join(sorted(self._entries)) or "<none>"
            raise RegistryError(f"Unknown component '{name}' in '{self.category}'. Available: {available}")
        return self._entries[name]

    def list_entries(self) -> list[RegistryEntry[T]]:
        """Return all registered entries sorted by name."""
        return [self._entries[name] for name in sorted(self._entries)]

    def names(self) -> list[str]:
        """Return registered component names sorted alphabetically."""
        return sorted(self._entries)

    def clear(self) -> None:
        """Remove all entries from this registry."""
        self._entries.clear()


class ComponentCatalog:
    """Central catalog grouping per-category registries."""

    def __init__(self) -> None:
        self._registries: dict[str, Registry[Any]] = {}

    def get_registry(self, category: str) -> Registry[Any]:
        """Get an existing registry for a category or create it on first access."""
        if category not in self._registries:
            self._registries[category] = Registry(category)
        return self._registries[category]

    def categories(self) -> list[str]:
        """Return all registered category names sorted alphabetically."""
        return sorted(self._registries)

    def clear(self) -> None:
        """Clear all category registries (useful in isolated tests)."""
        self._registries.clear()


CATALOG = ComponentCatalog()
