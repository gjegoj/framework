"""Export validation, task-to-graph output wiring, and evaluation split selection."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from torch import Tensor, nn

from mlfw.config import ExperimentConfig, instantiate, resolve_callable
from mlfw.core import Category, ComponentCatalog, ConfigError, ExportError, Stage
from mlfw.data import PreparedData, TableDataset, collate_batch
from mlfw.export import (
    EXPORT_BATCH_SIZE,
    MANIFEST_SUFFIX,
    DeployableModel,
    Exporter,
    ExportManifest,
    append_suffix,
    export_model,
    validate_exporter_suffix,
    validate_exporter_suffixes,
)
from mlfw.models import ImageModel, Model
from mlfw.tasks import Task
from mlfw.transforms import extract_normalization

log = logging.getLogger(__name__)

EXPORT_DIRNAME = "export"
EXPORT_STEM = "model"


def export_manifest_path(run_dir: Path) -> Path:
    """Return the canonical ``model.json`` path inside ``run_dir``."""
    return append_suffix(run_dir / EXPORT_DIRNAME / EXPORT_STEM, MANIFEST_SUFFIX)


def export_destination(output_dir: Path, *, export_dir: Path | None = None) -> Path:
    """Return the base artifact stem path for exported files and manifest."""
    target_dir = export_dir if export_dir is not None else output_dir / EXPORT_DIRNAME
    return target_dir / EXPORT_STEM


def validate_checkpoint_collision(
    checkpoint_path: Path,
    exporters: Mapping[str, Exporter],
    destination: Path,
) -> None:
    """Reject export destinations that would overwrite ``checkpoint_path``."""
    resolved_checkpoint = checkpoint_path.resolve()
    if append_suffix(destination, MANIFEST_SUFFIX).resolve() == resolved_checkpoint:
        raise ConfigError(
            f"Export manifest would overwrite the input checkpoint '{checkpoint_path}'. "
            "Choose another run.output_dir or --output-dir.",
        )
    for name, exporter in exporters.items():
        artifact = exporter.artifact_path(destination)
        protected = (artifact, *exporter.sidecar_files(artifact))
        if any(path.resolve() == resolved_checkpoint for path in protected):
            raise ConfigError(
                f"export.{name} would overwrite the input checkpoint '{checkpoint_path}'. "
                "Choose another run.output_dir or --output-dir.",
            )


def validate_exports(config: ExperimentConfig, catalog: ComponentCatalog) -> None:
    """Validate ``tasks.<name>.export`` modes and exporter suffix uniqueness before loading data."""
    task_registry = catalog.lookup(Category.TASKS)
    for task_name, task_config in config.tasks.items():
        if task_config.export is None:
            continue
        task_target = resolve_callable(task_config, task_registry)
        if isinstance(task_target, type) and issubclass(task_target, Task):
            allowed = task_target.allowed_export_modes()
            if task_config.export not in allowed:
                raise ConfigError(
                    f"tasks.{task_name}.export: {task_target.__name__} supports "
                    f"{list(allowed)}, got {task_config.export!r}.",
                )

    if not config.export:
        return
    export_registry = catalog.lookup(Category.EXPORT)
    exporter_classes: dict[str, type[Exporter]] = {}
    for name, export_config in config.export.items():
        target = resolve_callable(export_config, export_registry)
        if not isinstance(target, type):
            continue
        if not issubclass(target, Exporter):
            raise ConfigError(
                f"export.{name} ({export_config.target}) must build an mlfw.export.Exporter, got {target.__name__}.",
            )
        validate_exporter_suffix(target)
        exporter_classes[name] = target
    validate_exporter_suffixes(exporter_classes)


def build_exporters(config: ExperimentConfig, catalog: ComponentCatalog) -> dict[str, Exporter]:
    """Instantiate configured export backends and verify unique output file suffixes."""
    if not config.export:
        return {}
    registry = catalog.lookup(Category.EXPORT)
    exporters: dict[str, Exporter] = {}
    for name, export_config in config.export.items():
        exporter = instantiate(export_config, registry)
        if not isinstance(exporter, Exporter):
            raise ConfigError(
                f"export.{name} ({export_config.target}) must build an mlfw.export.Exporter, "
                f"got {type(exporter).__name__}.",
            )
        exporters[name] = exporter
    validate_exporter_suffixes(exporters)
    return exporters


def check_export_runtime(exporters: Mapping[str, Exporter]) -> None:
    """Check the selected exporters before loading data or building a model."""
    for name, exporter in exporters.items():
        try:
            exporter.check_runtime()
        except ConfigError as exc:
            raise ConfigError(f"export.{name}: {exc}") from exc


def resolve_task_export(
    task: Task,
    requested: str | None = None,
    *,
    head: nn.Module | None = None,
) -> tuple[str, nn.Module | None, dict[str, Any]]:
    """Resolve export mode, postprocessing module, and manifest metadata for ``task``."""
    outputs_cosines = bool(getattr(head, "outputs_cosines", False))
    requested_mode = (
        "raw" if requested is None and outputs_cosines and "raw" in type(task).allowed_export_modes() else requested
    )
    resolved = task.resolve_export(requested_mode)
    metadata = resolved.metadata
    if outputs_cosines and resolved.mode == "raw":
        metadata = {**metadata, "cosines": True}
    return resolved.mode, resolved.postprocess, metadata


def select_eval_dataset(datasets: Mapping[str, TableDataset], *, warn_on_train: bool = False) -> TableDataset:
    """Pick the first non-empty split preferring ``val``, then ``test``, then ``train``."""
    for stage in (Stage.VAL, Stage.TEST, Stage.TRAIN):
        dataset = datasets.get(stage)
        if dataset is not None and len(dataset) > 0:
            if warn_on_train and stage is Stage.TRAIN:
                log.info("No val/test split available; export uses train rows and train transforms.")
            return dataset
    raise ExportError("Model export requires at least one non-empty dataset split.")


def export_assembled_model(
    config: ExperimentConfig,
    *,
    model: nn.Module,
    tasks: Mapping[str, Task],
    prepared: PreparedData,
    exporters: Mapping[str, Exporter],
    destination: Path,
) -> ExportManifest:
    """Wrap ``model`` and ``tasks`` into a ``DeployableModel`` and execute ``exporters``.

    The example rows and the recorded input normalization come from the same split
    (``val``, then ``test``, then ``train``) so the manifest describes one consistent preprocessing.
    """
    if not isinstance(model, Model):
        raise ExportError(f"Model export requires an mlfw.models.Model, got {type(model).__name__}.")

    dataset = select_eval_dataset(prepared.datasets, warn_on_train=True)
    rows = [dataset[index] for index in range(min(len(dataset), EXPORT_BATCH_SIZE))]
    input_names, example, input_normalization = _prepare_export_inputs(
        model,
        collate_batch(rows).inputs,
        prepared.info.inputs.keys(),
        extract_normalization(dataset.transforms),
    )

    postprocessors: dict[str, nn.Module | None] = {}
    output_modes: dict[str, str] = {}
    output_metadata: dict[str, dict[str, Any]] = {}
    for name, task in tasks.items():
        mode, postprocessor, metadata = resolve_task_export(
            task,
            config.tasks[name].export,
            head=model.heads[name],
        )
        postprocessors[name] = postprocessor
        output_modes[name] = mode
        output_metadata[name] = metadata

    graph = DeployableModel(model, input_names, postprocessors)

    manifest = export_model(
        graph,
        example,
        exporters,
        destination,
        input_normalization=input_normalization,
        output_modes=output_modes,
        output_metadata=output_metadata,
    )
    log.info("Exported %d artifact(s) to %s", len(manifest.artifacts), destination.parent)
    return manifest


def _prepare_export_inputs(
    model: Model,
    raw_inputs: Mapping[str, Any],
    available_inputs: Iterable[str],
    raw_normalization: Mapping[str, Mapping[str, Any]],
) -> tuple[tuple[str, ...], tuple[Tensor, ...], dict[str, Mapping[str, Any]]]:
    if isinstance(model, ImageModel):
        source_key = model.inputs[0]
        export_name = source_key if len(model.inputs) == 1 else "image"
        tensor = _extract_example_tensor(raw_inputs, source_key, slice_view=model.views > 1)
        normalization = _resolve_image_normalization(model.inputs, export_name, raw_normalization)
        return (export_name,), (tensor,), normalization

    input_names = tuple(available_inputs)
    tensors = tuple(_extract_example_tensor(raw_inputs, name, slice_view=False) for name in input_names)
    return input_names, tensors, dict(raw_normalization)


def _extract_example_tensor(raw_inputs: Mapping[str, Any], name: str, *, slice_view: bool) -> Tensor:
    if name not in raw_inputs:
        raise ExportError(f"Export example is missing input '{name}'. Available: {sorted(raw_inputs)}.")
    value = raw_inputs[name]
    if not isinstance(value, Tensor):
        raise ExportError(f"Export input '{name}' must be a Tensor, got {type(value).__name__}.")
    if slice_view and value.ndim == 5:
        value = value[:, 0]
    if value.ndim < 1:
        raise ExportError(f"Export input '{name}' must include a batch axis, got scalar shape ().")
    batch_size = value.shape[0]
    if batch_size < EXPORT_BATCH_SIZE:
        repeats = (EXPORT_BATCH_SIZE + batch_size - 1) // batch_size
        value = value.repeat(repeats, *(1,) * (value.ndim - 1))[:EXPORT_BATCH_SIZE]
    return value.detach().cpu()


def _resolve_image_normalization(
    input_names: tuple[str, ...],
    export_name: str,
    raw_normalization: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if len(input_names) == 1:
        source_normalization = raw_normalization.get(input_names[0])
        return {export_name: source_normalization} if source_normalization is not None else {}
    entries = [raw_normalization.get(key) for key in input_names]
    if all(entry is None for entry in entries):
        return {}
    if any(entry is None for entry in entries) or any(entry != entries[0] for entry in entries[1:]):
        log.warning(
            "Grouped image inputs %s have inconsistent normalization; omitting normalization from manifest.",
            list(input_names),
        )
        return {}
    assert entries[0] is not None
    return {export_name: entries[0]}
