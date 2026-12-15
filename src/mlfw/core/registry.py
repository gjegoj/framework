"""Lightweight decorator registry with optional external module fallbacks."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Collection, Sequence
from typing import Any

from mlfw.core.errors import RegistryError

type TypeCoercer = Callable[[Any], Any]


def _normalize_strings(values: str | Collection[str]) -> list[str]:
    items = [values] if isinstance(values, str) else list(values)
    return list(dict.fromkeys(items))


class Registry[T]:
    """Maps short names to classes/callables, with optional fallback module lookup."""

    def __init__(
        self,
        category: str,
        *,
        fallback_modules: str | Sequence[str] = (),
        fallback_filter: Callable[[Any], bool] | None = None,
        injected_params: str | Collection[str] = (),
        catalog: ComponentCatalog | None = None,
    ) -> None:
        self.category = str(category)
        self._entries: dict[str, Callable[..., T]] = {}
        self._fallback_modules: list[str] = _normalize_strings(fallback_modules)
        self._fallback_filter = fallback_filter
        self._injected_params: set[str] = set(_normalize_strings(injected_params))
        self._catalog = catalog

    @property
    def fallback_modules(self) -> tuple[str, ...]:
        """Module paths searched when a name is not explicitly registered."""
        return tuple(self._fallback_modules)

    @property
    def fallback_filter(self) -> Callable[[Any], bool] | None:
        """Predicate filtering callables resolved via `fallback_modules`."""
        return self._fallback_filter

    @property
    def injected_params(self) -> frozenset[str]:
        """Names whose presence static validation can defer until assembly.

        Registering a name does not supply a value. The builder must provide it
        when constructing a component that requires it.
        """
        return frozenset(self._injected_params)

    def type_coercers(self) -> dict[type, TypeCoercer]:
        """Return the owning catalog's converters. Standalone registries have none."""
        return self._catalog.type_coercers() if self._catalog is not None else {}

    def add_fallback_modules(self, modules: str | Sequence[str]) -> None:
        """Append fallback module paths idempotently."""
        for module_name in _normalize_strings(modules):
            if module_name not in self._fallback_modules:
                self._fallback_modules.append(module_name)

    def set_fallback_filter(self, predicate: Callable[[Any], bool] | None) -> None:
        """Set or replace the predicate filtering fallback-resolved callables."""
        self._fallback_filter = predicate

    def add_injected_params(self, params: str | Collection[str]) -> None:
        """Allow static validation to defer the named arguments across this category."""
        self._injected_params.update(_normalize_strings(params))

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
            for module_name in self._fallback_modules:
                try:
                    module = importlib.import_module(module_name)
                except ModuleNotFoundError as exc:
                    if exc.name is not None and (module_name == exc.name or module_name.startswith(f"{exc.name}.")):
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
        injected_params: str | Collection[str] = (),
    ) -> Registry[Any]:
        """Get or create a category registry, attaching any fallback modules, filter, or injected params."""
        key = str(category)
        if key not in self._registries:
            self._registries[key] = Registry(
                key,
                fallback_modules=fallback_modules,
                fallback_filter=fallback_filter,
                injected_params=injected_params,
                catalog=self,
            )
        else:
            if fallback_modules:
                self._registries[key].add_fallback_modules(fallback_modules)
            if fallback_filter is not None:
                self._registries[key].set_fallback_filter(fallback_filter)
            if injected_params:
                self._registries[key].add_injected_params(injected_params)
        return self._registries[key]

    def lookup(self, category: str) -> Registry[Any]:
        """Look up a category without adding it to the catalog.

        For an unknown category, dotted targets can still use the catalog's
        converters through a temporary empty registry. Use `registry` to register components.
        """
        registry = self._registries.get(str(category))
        return registry if registry is not None else Registry(category, catalog=self)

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

    def merge(self, other: ComponentCatalog) -> None:
        """Merge registrations, appending fallback modules and combining injected parameter names.

        Conflicting explicit component names raise ``RegistryError``. An incoming
        non-null filter replaces the category filter. Incoming converters take
        precedence for matching types.
        """
        for category in other.categories():
            source_registry = other.registry(category)
            target_registry = self.registry(
                category,
                fallback_modules=source_registry.fallback_modules,
                fallback_filter=source_registry.fallback_filter,
                injected_params=source_registry.injected_params,
            )
            for name, target in source_registry.entries().items():
                target_registry.register(name)(target)
        for target_type, coercer in other.type_coercers().items():
            self.register_type_coercer(target_type, coercer)


CATALOG = ComponentCatalog()
