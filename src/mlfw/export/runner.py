"""Export orchestrator: prepare graph state, run exporters, verify parity, and write manifest."""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch import Tensor

from mlfw.core import ConfigError
from mlfw.export.base import (
    BATCH_AXIS,
    Exporter,
    append_suffix,
    validate_example_batch,
    validate_exporter_suffixes,
)
from mlfw.export.deployable import DeployableModel, as_outputs
from mlfw.export.manifest import (
    MANIFEST_SUFFIX,
    ArtifactRecord,
    ExportManifest,
    InputRecord,
    OutputRecord,
)
from mlfw.export.verify import verify_artifact

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _StagedArtifact:
    record: ArtifactRecord
    exporter: Exporter
    path: Path
    sidecars: tuple[Path, ...]


def export_model(
    graph: DeployableModel,
    example: tuple[Tensor, ...],
    exporters: Mapping[str, Exporter],
    destination: Path,
    *,
    input_normalization: Mapping[str, Mapping[str, Any]] | None = None,
    output_modes: Mapping[str, str] | None = None,
    output_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExportManifest:
    """Export ``graph`` through all configured ``exporters``, verify each artifact, and write ``model.json``.

    Artifacts are written and verified inside a sibling temporary directory first so a conversion
    or parity failure leaves any previously exported bundle in ``destination.parent`` untouched.

    Args:
        graph (DeployableModel): Positional tensor wrapper around the trained model.
        example (tuple[Tensor, ...]): CPU example tensors with batch size ``>= 2``.
        exporters (Mapping[str, Exporter]): Named exporters to execute in order.
        destination (Path): Suffix-free target path stem (e.g. ``outputs/run/export/model``).
        input_normalization (Mapping[str, Mapping[str, Any]] | None): Optional per-input normalization stats.
        output_modes (Mapping[str, str] | None): Optional per-output export mode labels for the manifest.
        output_metadata (Mapping[str, Mapping[str, Any]] | None): Optional per-output manifest metadata.

    Returns:
        ExportManifest: Manifest summarizing exported inputs, outputs, artifacts, and parity results.
    """
    _validate_known_keys(graph.input_names, input_normalization, label="input_normalization")
    _validate_known_keys(graph.output_names, output_modes, label="output_modes")
    _validate_known_keys(graph.output_names, output_metadata, label="output_metadata")
    if not exporters:
        return ExportManifest(inputs=(), outputs=(), artifacts=())
    validate_exporter_suffixes(exporters)

    cpu_example = tuple(tensor.detach().cpu() for tensor in example)
    validate_example_batch(cpu_example, graph.input_names)

    created_parent = not destination.parent.exists()
    with _export_context(graph):
        with torch.no_grad():
            reference_outputs = as_outputs(graph(*cpu_example))

        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as staging_root:
                staging_dir = Path(staging_root)
                staging_stem = staging_dir / destination.name
                staged = [
                    _stage_one(name, exporter, graph, cpu_example, staging_stem) for name, exporter in exporters.items()
                ]
                artifacts = tuple(item.record for item in staged)
                manifest = _build_manifest(
                    graph,
                    cpu_example,
                    reference_outputs,
                    artifacts,
                    input_normalization=input_normalization,
                    output_modes=output_modes,
                    output_metadata=output_metadata,
                )
                _publish_staged(staged, manifest, destination, staging_dir)
        except Exception:
            if created_parent:
                with suppress(OSError):
                    destination.parent.rmdir()
            raise

    return manifest


def _validate_known_keys(
    allowed: tuple[str, ...],
    values: Mapping[str, Any] | None,
    *,
    label: str,
) -> None:
    if not values:
        return
    if unknown := sorted(set(values) - set(allowed)):
        raise ConfigError(
            f"{label} contains unknown key(s) {unknown}; graph keys are {list(allowed)}.",
        )


def _stage_one(
    name: str,
    exporter: Exporter,
    graph: DeployableModel,
    example: tuple[Tensor, ...],
    staging_stem: Path,
) -> _StagedArtifact:
    staged_path = exporter.artifact_path(staging_stem)
    exporter.write(graph, example, staged_path)
    parity = verify_artifact(exporter, staged_path, graph, example) if exporter.verify else None
    if parity is None:
        log.warning("Exported '%s' without numerical verification (verify=False).", staged_path.name)
    sidecars = exporter.sidecar_files(staged_path)
    record = ArtifactRecord(
        name=name,
        file=staged_path.name,
        sidecars=tuple(sidecar.name for sidecar in sidecars),
        exporter=type(exporter).__name__,
        metadata=dict(exporter.metadata(staged_path)),
        parity=parity,
    )
    return _StagedArtifact(record=record, exporter=exporter, path=staged_path, sidecars=sidecars)


def _publish_staged(
    staged: list[_StagedArtifact],
    manifest: ExportManifest,
    destination: Path,
    staging_dir: Path,
) -> None:
    target_dir = destination.parent
    for item in staged:
        final_path = item.exporter.artifact_path(destination)
        new_sidecar_names = {sidecar.name for sidecar in item.sidecars}
        existing_sidecars = item.exporter.sidecar_files(final_path)
        for sidecar in item.sidecars:
            sidecar.replace(target_dir / sidecar.name)
        for stale_sidecar in existing_sidecars:
            if stale_sidecar.name not in new_sidecar_names:
                stale_sidecar.unlink(missing_ok=True)
        item.path.replace(final_path)

    manifest_path = append_suffix(destination, MANIFEST_SUFFIX)
    staged_manifest = staging_dir / manifest_path.name
    manifest.save(staged_manifest)
    staged_manifest.replace(manifest_path)


def _build_manifest(
    graph: DeployableModel,
    example: tuple[Tensor, ...],
    reference_outputs: tuple[Tensor, ...],
    artifacts: tuple[ArtifactRecord, ...],
    *,
    input_normalization: Mapping[str, Mapping[str, Any]] | None,
    output_modes: Mapping[str, str] | None,
    output_metadata: Mapping[str, Mapping[str, Any]] | None,
) -> ExportManifest:
    normalization = input_normalization or {}
    modes = output_modes or {}
    metadata_map = output_metadata or {}
    inputs = tuple(
        InputRecord(
            name=name,
            shape=_sample_shape(tensor),
            dtype=str(tensor.dtype).removeprefix("torch."),
            normalization=normalization.get(name),
        )
        for name, tensor in zip(graph.input_names, example, strict=True)
    )
    outputs = tuple(
        OutputRecord(
            name=name,
            mode=modes.get(name, "raw"),
            shape=_sample_shape(tensor),
            dtype=str(tensor.dtype).removeprefix("torch."),
            metadata=dict(metadata_map.get(name, {})),
        )
        for name, tensor in zip(graph.output_names, reference_outputs, strict=True)
    )
    return ExportManifest(inputs=inputs, outputs=outputs, artifacts=artifacts)


@contextmanager
def _export_context(graph: DeployableModel) -> Generator[None, None, None]:
    """Run export in CPU eval mode and restore caller device and training flags."""
    tensor: Tensor | None = next(graph.parameters(), None)
    if tensor is None:
        tensor = next(graph.buffers(), None)
    original_device = tensor.device if tensor is not None else torch.device("cpu")
    original_modes = {module: module.training for module in graph.modules()}
    try:
        graph.eval().to("cpu")
        with torch.autocast(device_type="cpu", enabled=False):
            yield
    finally:
        graph.to(original_device)
        for module, was_training in original_modes.items():
            module.training = was_training


def _sample_shape(tensor: Tensor) -> tuple[int, ...]:
    return tuple(int(size) for size in tensor.shape[BATCH_AXIS + 1 :])
