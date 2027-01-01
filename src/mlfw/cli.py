"""Typer CLI (`mlfw`) with explicit ComponentCatalog dependency injection."""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich import get_console
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from mlfw.config import (
    ExperimentConfig,
    TaskConfig,
    format_config_yaml,
    format_hpo_yaml,
    inspect_callable,
    load_config,
    load_hpo_config,
)
from mlfw.core import Category, ComponentCatalog, FrameworkError, RegistryError
from mlfw.hpo import HpoResult, run_hpo, validate_hpo
from mlfw.pipeline import (
    FRAMEWORK_KWARGS,
    Palette,
    evaluate_checkpoint,
    export_checkpoint,
    global_rank,
    is_exception_logged,
    load_builtin_packages,
    render_config_panel,
    render_export_table,
    render_test_by_source_table,
    run_experiment,
    scheduler_param_sources,
    validate_experiment,
)


@contextmanager
def _exit_on_error(console: Console) -> Generator[None]:
    try:
        yield
    except KeyboardInterrupt as exc:
        if not is_exception_logged(exc):
            console.print(f"[{Palette.WARNING}]Run interrupted by user.[/{Palette.WARNING}]")
        raise typer.Exit(code=130) from exc
    except FrameworkError as exc:
        if not is_exception_logged(exc):
            console.print(f"[{Palette.ERROR}]{exc.label}:[/{Palette.ERROR}] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        if is_exception_logged(exc):
            raise typer.Exit(code=1) from exc
        raise


def _resolve_catalog(catalog: ComponentCatalog | None) -> ComponentCatalog:
    return load_builtin_packages() if catalog is None else catalog


def _require_category(catalog: ComponentCatalog, category: str) -> None:
    categories = catalog.categories()
    if category not in categories:
        available = ", ".join(categories) or "<none>"
        raise RegistryError(f"Unknown category '{category}'. Available: {available}.")


def _render_component_list(catalog: ComponentCatalog, category: str | None, console: Console) -> None:
    categories = catalog.categories()
    if category is not None:
        _require_category(catalog, category)
        categories = [category]

    if not categories:
        console.print("No components registered yet.")
        return

    table = Table(title="Registered Components", border_style=Palette.MUTED)
    table.add_column("Category", style=Palette.ACCENT)
    table.add_column("Name / Namespace", style=Palette.SUCCESS)
    table.add_column("Description")

    for category_name in categories:
        registry = catalog.lookup(category_name)
        for name, target in registry.entries().items():
            table.add_row(category_name, name, inspect_callable(target).description or "-")
        for module_name in registry.fallback_modules:
            table.add_row(category_name, f"{module_name}.*", f"Direct lookup from `{module_name}`")

    console.print(table)


def _render_component_inspect(catalog: ComponentCatalog, category: str, name: str, console: Console) -> None:
    _require_category(catalog, category)
    registry = catalog.lookup(category)
    target = registry.get(name)
    summary = inspect_callable(target)
    derived_sources = scheduler_param_sources(target) if category == Category.SCHEDULERS else {}

    table = Table(title=f"{category}.{name}", border_style=Palette.MUTED)
    table.add_column("Parameter", style=Palette.ACCENT)
    table.add_column("Type", style=Palette.WARNING)
    table.add_column("Default / source", style=Palette.SUCCESS)

    for parameter in summary.parameters:
        default = parameter.default_repr
        if category == Category.HEADS and parameter.name == "in_features":
            default = "<inferred>"
        elif category == Category.TASKS and parameter.name == "weight":
            default = repr(TaskConfig.model_fields["weight"].default)
        elif parameter.name in FRAMEWORK_KWARGS.get(category, ()):
            default = "<framework>"
        elif parameter.name in derived_sources:
            default = f"<from {derived_sources[parameter.name]}>"
        elif category in (Category.LOSSES, Category.METRICS) and parameter.name in registry.injected_params:
            default = "<from task>" if parameter.required else f"<from task> or {default}"
        table.add_row(parameter.name, escape(parameter.type_repr), escape(default))

    if summary.description:
        console.print(summary.description, markup=False)
    console.print(table)
    if category == Category.TASKS and callable(get_modes := getattr(target, "allowed_export_modes", None)):
        modes = tuple(get_modes())
        if modes:
            formatted = ", ".join(f"{mode} (default)" if idx == 0 else mode for idx, mode in enumerate(modes))
            console.print(f"[{Palette.ACCENT}]Export modes:[/{Palette.ACCENT}] {formatted}")


def _render_metrics_table(metrics: Mapping[str, float]) -> Table:
    """Build a compact Rich table of scalar evaluation metrics."""
    table = Table(title="Test Metrics", border_style=Palette.MUTED)
    table.add_column("Metric", style=Palette.ACCENT)
    table.add_column("Value", style=Palette.SUCCESS, justify="right")
    for name, value in sorted(metrics.items()):
        table.add_row(Text(name), f"{value:.6f}")
    return table


def _render_hpo_table(result: HpoResult) -> Table:
    """Build a compact Rich summary table for a completed HPO study.

    Args:
        result (HpoResult): Summary returned by :func:`mlfw.hpo.run_hpo`.

    Returns:
        Rich table displaying study paths, best trial details, trial counts, and ClearML summary ID.
    """
    table = Table(title="HPO Summary", border_style=Palette.MUTED)
    table.add_column("Field", style=Palette.ACCENT)
    table.add_column("Value", style=Palette.SUCCESS, overflow="fold")

    best_trial = "-" if result.best_trial_number is None else str(result.best_trial_number)
    best_value = "-" if result.best_value is None else f"{result.best_value:.6f}"
    best_config = "-" if result.best_config_path is None else str(result.best_config_path)
    trials_summary = (
        f"{result.counts.get('complete', 0)} complete / "
        f"{result.counts.get('pruned', 0)} pruned / "
        f"{result.counts.get('failed', 0)} failed"
    )

    table.add_row("Study dir", Text(str(result.study_dir)))
    table.add_row("Best trial", Text(best_trial))
    table.add_row("Best value", Text(best_value))
    table.add_row("Trials", Text(trials_summary))
    table.add_row("best_config.yaml", Text(best_config))
    table.add_row("trials.csv", Text(str(result.trials_csv)))
    if result.summary_task_id is not None:
        table.add_row("ClearML summary", Text(result.summary_task_id))
    return table


def _write_schema(output: Path | None) -> None:
    payload = json.dumps(ExperimentConfig.model_json_schema(), indent=2, ensure_ascii=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        get_console().print(f"[{Palette.SUCCESS}]JSON schema written to {output}[/{Palette.SUCCESS}]")
        return
    typer.echo(payload)


def _register_hpo_command(cli: typer.Typer, catalog: ComponentCatalog | None) -> None:
    @cli.command()
    def hpo(
        config: Annotated[Path, typer.Argument(help="Path to HPO YAML configuration.")],
        validate_only: Annotated[
            bool,
            typer.Option("--validate-only", help="Validate HPO config and search branches without running trials."),
        ] = False,
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Run or validate an Optuna hyperparameter optimization study."""
        console = get_console()
        with _exit_on_error(console):
            hpo_config = load_hpo_config(config, overrides=overrides)
            if validate_only:
                validate_hpo(hpo_config, catalog=catalog)
                console.print(
                    f"[{Palette.SUCCESS}]HPO configuration and search branches are valid.[/{Palette.SUCCESS}]"
                )
                console.print(render_config_panel(format_hpo_yaml(hpo_config)))
                return
            result = run_hpo(hpo_config, catalog=catalog)
            console.print(_render_hpo_table(result))


def create_app(catalog: ComponentCatalog | None = None) -> typer.Typer:
    """Build the `mlfw` Typer CLI using an explicit catalog (or bootstrapped global default)."""
    cli = typer.Typer(name="mlfw", help="ML Framework v3 CLI", no_args_is_help=True)

    @cli.command()
    def validate(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Check declarations and constructor signatures without reading data or building a model."""
        console = get_console()
        with _exit_on_error(console):
            experiment_config = load_config(config, overrides=overrides)
            validate_experiment(experiment_config, catalog=catalog)

        console.print(f"[{Palette.SUCCESS}]Configuration and constructor signatures are valid.[/{Palette.SUCCESS}]")
        console.print(render_config_panel(format_config_yaml(experiment_config)))

    @cli.command(name="list")
    def list_components(
        category: Annotated[str | None, typer.Argument(help="Optional component category to filter by.")] = None,
    ) -> None:
        """List registered components and fallback namespaces across categories."""
        console = get_console()
        with _exit_on_error(console):
            _render_component_list(_resolve_catalog(catalog), category, console)

    @cli.command()
    def inspect(
        category: Annotated[str, typer.Argument(help="Component category (e.g. losses, transforms).")],
        name: Annotated[str, typer.Argument(help="Registered or fallback component name.")],
    ) -> None:
        """Show constructor parameters, types, and defaults for a component."""
        console = get_console()
        with _exit_on_error(console):
            _render_component_inspect(_resolve_catalog(catalog), category, name, console)

    @cli.command()
    def schema(
        output: Annotated[Path | None, typer.Option("--output", "-o", help="Write schema JSON to file.")] = None,
    ) -> None:
        """Generate JSON Schema for the resolved experiment after inheritance and interpolation."""
        _write_schema(output)

    @cli.command()
    def train(
        config: Annotated[Path, typer.Argument(help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Train, validate, and optionally test an experiment configuration."""
        console = get_console()
        with _exit_on_error(console):
            experiment_config = load_config(config, overrides=overrides)
            run_experiment(experiment_config, catalog=catalog)

    @cli.command()
    def test(
        checkpoint: Annotated[Path, typer.Option("--checkpoint", "-c", help="Path to trained checkpoint.")],
        config: Annotated[Path, typer.Option("--config", help="Path to experiment YAML configuration.")],
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Evaluate a trained checkpoint on the configured test split."""
        console = get_console()
        with _exit_on_error(console):
            experiment_config = load_config(config, overrides=overrides)
            result = evaluate_checkpoint(experiment_config, checkpoint=checkpoint, catalog=catalog)
            if global_rank() == 0:
                if result.metrics:
                    console.print(_render_metrics_table(result.metrics))
                source_table = render_test_by_source_table(result)
                if source_table is not None:
                    console.print(source_table)

    @cli.command()
    def export(
        checkpoint: Annotated[Path, typer.Option("--checkpoint", "-c", help="Path to trained checkpoint.")],
        config: Annotated[Path, typer.Option("--config", help="Path to experiment YAML configuration.")],
        output_dir: Annotated[
            Path | None,
            typer.Option(
                "--output-dir",
                "-o",
                help="Directory for exported artifacts (defaults to run.output_dir/export).",
            ),
        ] = None,
        overrides: Annotated[list[str] | None, typer.Argument(help="Dotlist overrides.")] = None,
    ) -> None:
        """Export a trained checkpoint using the configured export targets."""
        console = get_console()
        with _exit_on_error(console):
            experiment_config = load_config(config, overrides=overrides)
            manifest = export_checkpoint(
                experiment_config,
                checkpoint=checkpoint,
                output_dir=output_dir,
                catalog=catalog,
            )
            console.print(render_export_table(manifest))

    _register_hpo_command(cli, catalog)

    return cli


app = create_app()

if __name__ == "__main__":
    app()
