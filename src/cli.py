"""Typer CLI (`mlfw`) for validating configs, inspecting components, and exporting schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic_core import PydanticUndefined
from rich.console import Console
from rich.table import Table

from src.config import generate_json_schema, load_config
from src.core import CATALOG, ConfigError, RegistryError

app = typer.Typer(name="mlfw", help="ML Framework v3 CLI", no_args_is_help=True)
console = Console()


def _format_default(default: object) -> str:
    if default is PydanticUndefined:
        return "<required>"
    return repr(default)


def _format_annotation(annotation: object) -> str:
    if annotation is None:
        return "Any"
    return getattr(annotation, "__name__", str(annotation))


@app.command()
def validate(
    config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
    overrides: Annotated[
        list[str] | None, typer.Argument(help="Dotlist overrides (e.g. training.max_epochs=10).")
    ] = None,
) -> None:
    """Resolve and validate an experiment configuration without running training."""
    try:
        cfg = load_config(config, overrides=overrides)
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print("[green]Configuration is valid.[/green]")
    rendered = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    console.print(rendered, highlight=False)


@app.command(name="list")
def list_components(
    category: Annotated[str | None, typer.Argument(help="Optional component category to filter by.")] = None,
) -> None:
    """List registered components across all categories or within a single category."""
    categories = CATALOG.categories()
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
    table.add_column("Name", style="green")
    table.add_column("Description")

    for cat in categories:
        for entry in CATALOG.get_registry(cat).list_entries():
            table.add_row(cat, entry.name, entry.description or "-")

    console.print(table)


@app.command()
def inspect(
    category: Annotated[str, typer.Argument(help="Component category (e.g. optimizers, losses).")],
    name: Annotated[str, typer.Argument(help="Registered component name.")],
) -> None:
    """Show parameters, types, defaults, and descriptions for a registered component."""
    if category not in CATALOG.categories():
        available = ", ".join(CATALOG.categories()) or "<none>"
        console.print(f"[red]Unknown category '{category}'.[/red] Available: {available}")
        raise typer.Exit(code=1)

    try:
        entry = CATALOG.get_registry(category).get(name)
    except RegistryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"{category}.{entry.name}")
    table.add_column("Field", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Default", style="green")
    table.add_column("Description")

    for field_name, info in entry.config_model.model_fields.items():
        table.add_row(
            field_name,
            _format_annotation(info.annotation),
            _format_default(info.default),
            info.description or "-",
        )

    if entry.description:
        console.print(entry.description)
    console.print(table)


@app.command()
def schema(
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Write schema JSON to file.")] = None,
) -> None:
    """Generate JSON Schema for IDE autocompletion and component docs."""
    payload = json.dumps(generate_json_schema(CATALOG), indent=2, ensure_ascii=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        console.print(f"[green]JSON schema written to {output}[/green]")
        return
    typer.echo(payload)


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
    overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
) -> None:
    """Run experiment training (implemented in Stage 1)."""
    del config, overrides
    console.print("[yellow]`mlfw train` is not yet implemented (scheduled for Stage 1).[/yellow]")
    raise typer.Exit(code=2)


@app.command()
def export(
    checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Path to trained checkpoint.")],
    config: Annotated[Path, typer.Option("--config", help="Path to experiment YAML configuration.")],
) -> None:
    """Export a trained checkpoint (implemented in Stage 4)."""
    del checkpoint, config
    console.print("[yellow]`mlfw export` is not yet implemented (scheduled for Stage 4).[/yellow]")
    raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
