"""JSON Schema generator enriched with signature-introspected component metadata."""

from __future__ import annotations

from typing import Any

from mlfw.config.introspect import inspect_callable
from mlfw.config.schema import ExperimentConfig
from mlfw.core.registry import CATALOG, ComponentCatalog


def generate_json_schema(catalog: ComponentCatalog = CATALOG) -> dict[str, Any]:
    """Generate ExperimentConfig JSON Schema enriched with registered component signatures."""
    schema = ExperimentConfig.model_json_schema()
    schema["title"] = "ML Framework v3 Experiment Configuration"

    components: dict[str, dict[str, Any]] = {}
    for category in catalog.categories():
        registry = catalog.registry(category)
        entries_meta: dict[str, Any] = {}
        for name, target in registry.entries().items():
            summary = inspect_callable(target)
            entries_meta[name] = {
                "description": summary.description,
                "parameters": {
                    p.name: {
                        "type": p.type_repr,
                        "default": p.default_repr,
                        "required": p.required,
                    }
                    for p in summary.parameters
                },
            }
        components[category] = {
            "registered": entries_meta,
            "fallback_modules": list(registry.fallback_modules),
        }

    schema["x-components"] = components
    return schema
