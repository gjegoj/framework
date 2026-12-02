"""Typer CLI (`mlfw`) with explicit ComponentCatalog dependency injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from mlfw.config import generate_json_schema, inspect_callable, load_config, validate_experiment_components
from mlfw.core import CATALOG, ComponentCatalog, ConfigError, FrameworkError, RegistryError
from mlfw.pipeline import load_builtin_packages, run_experiment


def _resolve_catalog(catalog: ComponentCatalog | None) -> ComponentCatalog:
    if catalog is not None:
        return catalog
    load_builtin_packages()
    return CATALOG


def _render_component_list(catalog: ComponentCatalog, category: str | None, console: Console) -> None:
    categories = catalog.categories()
    if category is not None:
        if category not in categories:
            available = ", ".join(categories) or "<none>"
            console.print(f"[red]Unknown category '{category}'.[/red] Available: {available}")
            raise typer.Exit(code=1)
        categories = [category]

    if not categories:
        console.print("No components registered yet.")
        return

    table = Table(title="Registered Components")
    table.add_column("Category", style="cyan")
    table.add_column("Name / Namespace", style="green")
    table.add_column("Description")

    for cat in categories:
        reg = catalog.registry(cat)
        for name, target in reg.entries().items():
            table.add_row(cat, name, inspect_callable(target).description or "-")
        for mod_name in reg.fallback_modules:
            table.add_row(cat, f"{mod_name}.*", f"Direct lookup from `{mod_name}`")

    console.print(table)


def _render_component_inspect(catalog: ComponentCatalog, category: str, name: str, console: Console) -> None:
    if category not in catalog.categories():
        available = ", ".join(catalog.categories()) or "<none>"
        console.print(f"[red]Unknown category '{category}'.[/red] Available: {available}")
        raise typer.Exit(code=1)

    try:
        target = catalog.registry(category).get(name)
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    summary = inspect_callable(target)
    table = Table(title=f"{category}.{name}")
    table.add_column("Parameter", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Default", style="green")

    for param in summary.parameters:
        table.add_row(param.name, param.type_repr, param.default_repr)

    if summary.description:
        console.print(summary.description)
    console.print(table)


def create_app(catalog: ComponentCatalog | None = None) -> typer.Typer:
    """Build the `mlfw` Typer CLI bound to an explicit catalog (or bootstrapped global default)."""
    cli = typer.Typer(name="mlfw", help="ML Framework v3 CLI", no_args_is_help=True)
    console = Console()

    @cli.command()
    def validate(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Resolve and validate an experiment configuration without running training."""
        try:
            cfg = load_config(config, overrides=overrides)
            validate_experiment_components(cfg, _resolve_catalog(catalog))
        except ConfigError as exc:
            console.print(f"[red]Config error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        console.print("[green]Configuration is valid.[/green]")
        rendered = yaml.safe_dump(cfg.model_dump(mode="json", by_alias=True), sort_keys=False, allow_unicode=True)
        console.print(rendered, highlight=False)

    @cli.command(name="list")
    def list_components(
        category: Annotated[str | None, typer.Argument(help="Optional component category to filter by.")] = None,
    ) -> None:
        """List registered components and fallback namespaces across categories."""
        _render_component_list(_resolve_catalog(catalog), category, console)

    @cli.command()
    def inspect(
        category: Annotated[str, typer.Argument(help="Component category (e.g. losses, transforms).")],
        name: Annotated[str, typer.Argument(help="Registered or fallback component name.")],
    ) -> None:
        """Show constructor parameters, types, and defaults for a component."""
        _render_component_inspect(_resolve_catalog(catalog), category, name, console)

    @cli.command()
    def schema(
        output: Annotated[Path | None, typer.Option("--output", "-o", help="Write schema JSON to file.")] = None,
    ) -> None:
        """Generate JSON Schema for IDE autocompletion and component docs."""
        payload = json.dumps(generate_json_schema(_resolve_catalog(catalog)), indent=2, ensure_ascii=False)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload + "\n", encoding="utf-8")
            console.print(f"[green]JSON schema written to {output}[/green]")
            return
        typer.echo(payload)

    @cli.command()
    def train(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Train, validate, and optionally test an experiment configuration."""
        try:
            cfg = load_config(config, overrides=overrides)
            result = run_experiment(cfg, catalog=_resolve_catalog(catalog))
        except FrameworkError as exc:
            console.print(f"[red]Training failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        for name, value in sorted(result.metrics.items()):
            console.print(f"{name}: {value:.6f}")
        if result.best_checkpoint is not None:
            console.print(f"[green]Best checkpoint:[/green] {result.best_checkpoint}")

    @cli.command()
    def export(
        checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Path to trained checkpoint.")],
        config: Annotated[Path, typer.Option("--config", help="Path to experiment YAML configuration.")],
    ) -> None:
        """Export a trained checkpoint (implemented in Stage 4)."""
        del checkpoint, config
        console.print("[yellow]`mlfw export` is not yet implemented (scheduled for Stage 4).[/yellow]")
        raise typer.Exit(code=2)

    return cli


app = create_app()

if __name__ == "__main__":
    app()
