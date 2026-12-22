"""Deployment manifest schema and JSON serialization (`model.json`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlfw.core import ExportError
from mlfw.export.base import MANIFEST_SUFFIX
from mlfw.export.verify import Parity

__all__ = [
    "MANIFEST_SUFFIX",
    "ArtifactRecord",
    "ExportManifest",
    "InputRecord",
    "OutputRecord",
]


@dataclass(frozen=True, slots=True)
class InputRecord:
    """Single-sample input contract (without the leading batch dimension)."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    normalization: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class OutputRecord:
    """Single-sample output contract (without the leading batch dimension)."""

    name: str
    mode: str
    shape: tuple[int, ...]
    dtype: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """Metadata and numerical parity verdict for one exported artifact."""

    name: str
    file: str
    sidecars: tuple[str, ...]
    exporter: str
    metadata: dict[str, Any]
    parity: Parity | None


@dataclass(frozen=True, slots=True)
class ExportManifest:
    """Self-contained inference contract written next to exported model artifacts."""

    inputs: tuple[InputRecord, ...]
    outputs: tuple[OutputRecord, ...]
    artifacts: tuple[ArtifactRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest records to JSON-compatible primitives, omitting absent optional fields."""
        return {
            "inputs": [_input_dict(item) for item in self.inputs],
            "outputs": [_output_dict(item) for item in self.outputs],
            "artifacts": [_artifact_dict(item) for item in self.artifacts],
        }

    def save(self, path: Path) -> Path:
        """Write compact, readable JSON (inline scalar lists) to ``path`` and return it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_format_json(self.to_dict()) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> ExportManifest:
        """Read a serialized ``model.json`` manifest from ``path``."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            inputs = tuple(
                InputRecord(
                    name=str(item["name"]),
                    shape=tuple(int(dim) for dim in item["shape"]),
                    dtype=str(item["dtype"]),
                    normalization=dict(item["normalization"]) if item.get("normalization") is not None else None,
                )
                for item in payload.get("inputs", ())
            )
            outputs = tuple(
                OutputRecord(
                    name=str(item["name"]),
                    mode=str(item["mode"]),
                    shape=tuple(int(dim) for dim in item["shape"]),
                    dtype=str(item["dtype"]),
                    metadata=dict(item.get("metadata", {})),
                )
                for item in payload.get("outputs", ())
            )
            artifacts = tuple(_artifact_from_dict(item) for item in payload.get("artifacts", ()))
            return cls(inputs=inputs, outputs=outputs, artifacts=artifacts)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ExportError(f"Failed to load export manifest '{path}': {exc}") from exc


def _artifact_dict(record: ArtifactRecord) -> dict[str, Any]:
    parity = None
    if record.parity is not None:
        parity = {
            "batches": list(record.parity.batches),
            "max_diff": record.parity.max_diff,
            "allowance_used": record.parity.allowance_used,
            "atol": record.parity.atol,
            "rtol": record.parity.rtol,
        }
    return {
        "name": record.name,
        "file": record.file,
        "sidecars": list(record.sidecars),
        "exporter": record.exporter,
        "metadata": dict(record.metadata),
        "parity": parity,
    }


def _artifact_from_dict(item: Mapping[str, Any]) -> ArtifactRecord:
    raw_parity = item.get("parity")
    parity = (
        None
        if raw_parity is None
        else Parity(
            batches=tuple(int(size) for size in raw_parity["batches"]),
            max_diff=float(raw_parity["max_diff"]),
            allowance_used=float(raw_parity["allowance_used"]),
            atol=float(raw_parity["atol"]),
            rtol=float(raw_parity["rtol"]),
        )
    )
    return ArtifactRecord(
        name=str(item["name"]),
        file=str(item["file"]),
        sidecars=tuple(str(sidecar) for sidecar in item.get("sidecars", ())),
        exporter=str(item["exporter"]),
        metadata=dict(item.get("metadata", {})),
        parity=parity,
    )


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _format_json(value: Any, *, level: int = 0) -> str:
    if isinstance(value, dict):
        if not value:
            return "{}"
        pad = " " * (level * 2)
        inner = " " * ((level + 1) * 2)
        entries = [
            f"{inner}{json.dumps(str(key), ensure_ascii=False, allow_nan=False)}: {_format_json(val, level=level + 1)}"
            for key, val in value.items()
        ]
        return "{\n" + ",\n".join(entries) + f"\n{pad}}}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(_is_scalar(item) for item in value):
            return "[" + ", ".join(json.dumps(item, ensure_ascii=False, allow_nan=False) for item in value) + "]"
        pad = " " * (level * 2)
        inner = " " * ((level + 1) * 2)
        entries = [f"{inner}{_format_json(item, level=level + 1)}" for item in value]
        return "[\n" + ",\n".join(entries) + f"\n{pad}]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _input_dict(record: InputRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": record.name,
        "shape": list(record.shape),
        "dtype": record.dtype,
    }
    if record.normalization is not None:
        payload["normalization"] = dict(record.normalization)
    return payload


def _output_dict(record: OutputRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": record.name,
        "mode": record.mode,
        "shape": list(record.shape),
        "dtype": record.dtype,
    }
    if record.metadata:
        payload["metadata"] = dict(record.metadata)
    return payload
