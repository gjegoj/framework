"""Typer CLI (`mlfw`) with explicit ComponentCatalog dependency injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich import get_console
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from mlfw.config import (
    ExperimentConfig,
    format_config_yaml,
    inspect_callable,
    load_config,
    validate_experiment_components,
)
from mlfw.core import CATALOG, ComponentCatalog, ConfigError, DataError, FrameworkError, ModelError, RegistryError
from mlfw.pipeline import YAML_THEME, Palette, global_rank, load_builtin_packages, run_experiment

_ERROR_LABELS: tuple[tuple[type[FrameworkError], str], ...] = (
    (ConfigError, "Config error"),
    (DataError, "Data error"),
    (ModelError, "Model error"),
    (RegistryError, "Registry error"),
)


def _error_label(exc: FrameworkError) -> str:
    for error_type, label in _ERROR_LABELS:
        if isinstance(exc, error_type):
            return label
    return "Error"


def _show_config(cfg: ExperimentConfig, console: Console) -> None:
    console.print(
        Panel(
            Syntax(format_config_yaml(cfg), "yaml", theme=YAML_THEME, background_color="default", word_wrap=True),
            title="Run",
            border_style=Palette.MUTED,
            expand=False,
        ),
    )


def _resolve_catalog(catalog: ComponentCatalog | None) -> ComponentCatalog:
    if catalog is not None:
        return catalog
    load_builtin_packages()
    return CATALOG


def _require_category(catalog: ComponentCatalog, category: str, console: Console) -> None:
    categories = catalog.categories()
    if category not in categories:
        available = ", ".join(categories) or "<none>"
        console.print(f"[{Palette.ERROR}]Unknown category '{category}'.[/{Palette.ERROR}] Available: {available}")
        raise typer.Exit(code=1)


def _render_component_list(catalog: ComponentCatalog, category: str | None, console: Console) -> None:
    categories = catalog.categories()
    if category is not None:
        _require_category(catalog, category, console)
        categories = [category]

    if not categories:
        console.print("No components registered yet.")
        return

    table = Table(title="Registered Components", border_style=Palette.MUTED)
    table.add_column("Category", style=Palette.ACCENT)
    table.add_column("Name / Namespace", style=Palette.SUCCESS)
    table.add_column("Description")

    for cat in categories:
        reg = catalog.registry(cat)
        for name, target in reg.entries().items():
            table.add_row(cat, name, inspect_callable(target).description or "-")
        for mod_name in reg.fallback_modules:
            table.add_row(cat, f"{mod_name}.*", f"Direct lookup from `{mod_name}`")

    console.print(table)


def _render_component_inspect(catalog: ComponentCatalog, category: str, name: str, console: Console) -> None:
    _require_category(catalog, category, console)

    try:
        target = catalog.registry(category).get(name)
    except RegistryError as exc:
        console.print(f"[{Palette.ERROR}]{escape(str(exc))}[/{Palette.ERROR}]")
        raise typer.Exit(code=1) from exc

    summary = inspect_callable(target)
    table = Table(title=f"{category}.{name}", border_style=Palette.MUTED)
    table.add_column("Parameter", style=Palette.ACCENT)
    table.add_column("Type", style=Palette.WARNING)
    table.add_column("Default", style=Palette.SUCCESS)

    for param in summary.parameters:
        table.add_row(param.name, param.type_repr, param.default_repr)

    if summary.description:
        console.print(summary.description, markup=False)
    console.print(table)


def create_app(catalog: ComponentCatalog | None = None) -> typer.Typer:
    """Build the `mlfw` Typer CLI bound to an explicit catalog (or bootstrapped global default)."""
    cli = typer.Typer(name="mlfw", help="ML Framework v3 CLI", no_args_is_help=True)

    @cli.command()
    def validate(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Resolve and validate an experiment configuration without running training."""
        console = get_console()
        try:
            cfg = load_config(config, overrides=overrides)
            validate_experiment_components(cfg, _resolve_catalog(catalog))
        except FrameworkError as exc:
            console.print(f"[{Palette.ERROR}]{_error_label(exc)}:[/{Palette.ERROR}] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

        console.print(f"[{Palette.SUCCESS}]Configuration is valid.[/{Palette.SUCCESS}]")
        _show_config(cfg, console)

    @cli.command(name="list")
    def list_components(
        category: Annotated[str | None, typer.Argument(help="Optional component category to filter by.")] = None,
    ) -> None:
        """List registered components and fallback namespaces across categories."""
        _render_component_list(_resolve_catalog(catalog), category, get_console())

    @cli.command()
    def inspect(
        category: Annotated[str, typer.Argument(help="Component category (e.g. losses, transforms).")],
        name: Annotated[str, typer.Argument(help="Registered or fallback component name.")],
    ) -> None:
        """Show constructor parameters, types, and defaults for a component."""
        _render_component_inspect(_resolve_catalog(catalog), category, name, get_console())

    @cli.command()
    def schema(
        output: Annotated[Path | None, typer.Option("--output", "-o", help="Write schema JSON to file.")] = None,
    ) -> None:
        """Generate ExperimentConfig JSON Schema for IDE autocompletion."""
        payload = json.dumps(ExperimentConfig.model_json_schema(), indent=2, ensure_ascii=False)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload + "\n", encoding="utf-8")
            get_console().print(f"[{Palette.SUCCESS}]JSON schema written to {output}[/{Palette.SUCCESS}]")
            return
        typer.echo(payload)

    @cli.command()
    def train(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Train, validate, and optionally test an experiment configuration."""
        console = get_console()
        try:
            cfg = load_config(config, overrides=overrides)
            if global_rank() == 0:
                _show_config(cfg, console)
            run_experiment(cfg, catalog=_resolve_catalog(catalog))
        except FrameworkError as exc:
            console.print(f"[{Palette.ERROR}]{_error_label(exc)}:[/{Palette.ERROR}] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc

    @cli.command()
    def export(
        checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Path to trained checkpoint.")],
        config: Annotated[Path, typer.Option("--config", help="Path to experiment YAML configuration.")],
    ) -> None:
        """Export a trained checkpoint (implemented in Stage 4)."""
        del checkpoint, config
        get_console().print(
            f"[{Palette.WARNING}]`mlfw export` is not yet implemented (scheduled for Stage 4).[/{Palette.WARNING}]",
        )
        raise typer.Exit(code=2)

    return cli


app = create_app()

if __name__ == "__main__":
    app()
