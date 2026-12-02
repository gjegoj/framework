"""JSON Schema generator for IDE autocompletion and component documentation."""

from __future__ import annotations

from typing import Any

from src.config.schema import ExperimentConfig
from src.core.registry import CATALOG, ComponentCatalog


def generate_json_schema(catalog: ComponentCatalog = CATALOG) -> dict[str, Any]:
    """Generate ExperimentConfig JSON Schema enriched with registered component schemas."""
    schema = ExperimentConfig.model_json_schema()
    schema["title"] = "ML Framework v3 Experiment Configuration"

    components: dict[str, dict[str, Any]] = {}
    for category in catalog.categories():
        registry = catalog.get_registry(category)
        components[category] = {
            entry.name: {
                "description": entry.description,
                "schema": entry.config_model.model_json_schema(),
            }
            for entry in registry.list_entries()
        }

    schema["x-components"] = components
    return schema
