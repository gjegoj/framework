"""Exporter extension point and shared export helpers."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import Tensor

from mlfw.core import ConfigError, ExportError
from mlfw.export.deployable import DeployableModel

type Runnable = Callable[[tuple[Tensor, ...]], tuple[Tensor, ...]]

ABSOLUTE_TOLERANCE = 1e-4
RELATIVE_TOLERANCE = 1e-3
EXPORT_BATCH_SIZE = 2
BATCH_AXIS = 0
MANIFEST_SUFFIX = "json"


def append_suffix(destination: Path, suffix: str) -> Path:
    """Append ``.{suffix}`` to ``destination`` without replacing existing dots in the stem."""
    return destination.parent / f"{destination.name}.{suffix}"


def validate_exporter_suffix(cls: type[Exporter]) -> str:
    """Validate that an ``Exporter`` subclass defines a clean, dot-free file suffix."""
    suffix = getattr(cls, "suffix", None)
    if (
        not isinstance(suffix, str)
        or not suffix
        or suffix != suffix.strip()
        or suffix.startswith(".")
        or "/" in suffix
        or "\\" in suffix
        or any(ch.isspace() for ch in suffix)
    ):
        raise ConfigError(
            f"Exporter '{cls.__name__}' must define a valid file suffix without leading dot, got {suffix!r}.",
        )
    if suffix == MANIFEST_SUFFIX:
        raise ConfigError(
            f"Exporter '{cls.__name__}' cannot use reserved manifest suffix '.{MANIFEST_SUFFIX}'.",
        )
    return suffix


def validate_exporter_suffixes(exporters: Mapping[str, Exporter | type[Exporter]]) -> None:
    """Reject two configured exporters that would overwrite the same artifact file."""
    seen: dict[str, str] = {}
    for name, item in exporters.items():
        exporter_cls = item if isinstance(item, type) else type(item)
        suffix = validate_exporter_suffix(exporter_cls)
        if suffix in seen:
            raise ConfigError(
                f"export.{seen[suffix]} and export.{name} both write '.{suffix}' artifacts. "
                "Configure at most one exporter per file suffix.",
            )
        seen[suffix] = name


def dynamic_batch_shapes(example: tuple[Tensor, ...]) -> tuple[tuple[Mapping[int, Any], ...]]:
    """Declare a shared symbolic batch axis across all positional inputs of ``DeployableModel``."""
    batch = torch.export.Dim("batch")
    return (tuple({BATCH_AXIS: batch} for _ in example),)


def resolve_tensor_names(names: tuple[str, ...], *, prefix: str, generic: bool) -> list[str]:
    """Keep domain ``names`` or replace them with ``prefix`` (single) / ``{prefix}_{i}`` (multiple)."""
    if not generic:
        return list(names)
    if len(names) == 1:
        return [prefix]
    return [f"{prefix}_{index}" for index in range(len(names))]


def _validate_tolerances(
    atol: float | None,
    rtol: float | None,
    *,
    defaults: tuple[float, float],
    verify: bool,
) -> tuple[float, float]:
    if not isinstance(verify, bool):
        raise ConfigError(f"Exporter 'verify' must be a bool, got {verify!r}.")
    if not verify and (atol is not None or rtol is not None):
        raise ConfigError(
            f"Exporter received custom tolerances (atol={atol}, rtol={rtol}) with verify=False. "
            "Enable verification or omit custom tolerances.",
        )
    default_atol, default_rtol = defaults
    raw_atol = default_atol if atol is None else atol
    raw_rtol = default_rtol if rtol is None else rtol
    for name, value in (("atol", raw_atol), ("rtol", raw_rtol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ConfigError(f"Exporter '{name}' must be a finite nonnegative number, got {value!r}.")
    resolved_atol, resolved_rtol = float(raw_atol), float(raw_rtol)
    if resolved_atol + resolved_rtol <= 0.0:
        raise ConfigError(
            f"Exporter requires atol + rtol > 0 for numerical verification, got atol={atol!r}, rtol={rtol!r}.",
        )
    return resolved_atol, resolved_rtol


def validate_example_batch(example: tuple[Tensor, ...], input_names: tuple[str, ...]) -> None:
    """Validate that ``example`` matches ``input_names``, shares one batch size, and has ``>= EXPORT_BATCH_SIZE``."""
    if len(example) != len(input_names):
        raise ExportError(
            f"Expected {len(input_names)} example tensor(s) ({', '.join(input_names)}), got {len(example)}.",
        )
    expected_batch: int | None = None
    for name, tensor in zip(input_names, example, strict=True):
        if tensor.ndim < 1:
            raise ExportError(f"Export example for '{name}' must include a batch axis, got scalar shape ().")
        batch_size = int(tensor.shape[BATCH_AXIS])
        if batch_size < EXPORT_BATCH_SIZE:
            raise ExportError(
                f"Export example for '{name}' has batch size {batch_size}; "
                f"at least {EXPORT_BATCH_SIZE} rows are required to keep the batch axis dynamic.",
            )
        if expected_batch is None:
            expected_batch = batch_size
        elif batch_size != expected_batch:
            raise ExportError(
                f"Export example inputs must share one batch size, got {expected_batch} for '{input_names[0]}' "
                f"and {batch_size} for '{name}'.",
            )


class Exporter(ABC):
    """Base extension point for serialization backends that write and reload a ``DeployableModel``.

    Subclasses declare a dot-free ``suffix`` and implement ``write`` and ``load`` so every written artifact
    can be numerically verified in its target runtime.

    Args:
        atol (float | None): Absolute tolerance for numerical verification. ``None`` uses backend defaults.
        rtol (float | None): Relative tolerance for numerical verification. ``None`` uses backend defaults.
        verify (bool): Whether to run post-export numerical parity verification. Defaults to ``True``.
    """

    suffix: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "suffix" in cls.__dict__:
            validate_exporter_suffix(cls)

    def __init__(
        self,
        *,
        atol: float | None = None,
        rtol: float | None = None,
        verify: bool = True,
    ) -> None:
        validate_exporter_suffix(type(self))
        self.atol, self.rtol = _validate_tolerances(
            atol,
            rtol,
            defaults=self._default_tolerances(),
            verify=verify,
        )
        self.verify = verify

    def _default_tolerances(self) -> tuple[float, float]:
        """Return default ``(atol, rtol)`` tolerances when callers omit overrides.

        Subclasses reading their own attributes here must assign them before calling ``super().__init__()``.
        """
        return ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE

    def check_runtime(self) -> None:
        """Check runtime prerequisites before training or standalone export. No extras by default."""
        return None

    def verify_batches(self, written_batch: int) -> tuple[int, ...]:
        """Return batch sizes tested during post-export numerical parity verification."""
        return (written_batch, 1) if written_batch != 1 else (1,)

    def artifact_path(self, destination: Path) -> Path:
        """Build the primary artifact path from a suffix-free ``destination`` stem."""
        return append_suffix(destination, self.suffix)

    def sidecar_files(self, path: Path) -> tuple[Path, ...]:
        """Return companion files that must travel alongside ``path`` (empty for single-file formats)."""
        del path
        return ()

    def metadata(self, path: Path) -> dict[str, Any]:
        """Return backend-specific facts read from the written artifact (e.g. actual ONNX opset)."""
        del path
        return {}

    @abstractmethod
    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        """Serialize ``graph`` traced on ``example`` to ``path``."""

    @abstractmethod
    def load(self, path: Path) -> Runnable:
        """Load the written artifact at ``path`` and return a positional callable for verification.

        The returned ``Runnable`` must always return a ``tuple[Tensor, ...]`` (e.g. via ``as_outputs``).
        """
