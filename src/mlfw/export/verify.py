"""Multi-batch numerical parity verification for exported model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from mlfw.core import ExportError
from mlfw.export.base import BATCH_AXIS, Exporter
from mlfw.export.deployable import DeployableModel, as_outputs


@dataclass(frozen=True, slots=True)
class Parity:
    """Numerical agreement between an exported artifact and the source PyTorch graph.

    Non-floating outputs must match exactly; tolerances apply to floating outputs only.

    Attributes:
        batches (tuple[int, ...]): Batch sizes tested during verification.
        max_diff (float): Absolute difference at the element with the highest ``allowance_used``.
        allowance_used (float): Worst ratio ``|diff| / (atol + rtol * |expected|)``; passes when ``<= 1.0``.
        atol (float): Absolute tolerance used for verification.
        rtol (float): Relative tolerance used for verification.
    """

    batches: tuple[int, ...]
    max_diff: float
    allowance_used: float
    atol: float
    rtol: float

    @property
    def within_tolerance(self) -> bool:
        """Return whether every verified element stayed within ``atol + rtol * |expected|``."""
        return self.allowance_used <= 1.0


def verify_artifact(
    exporter: Exporter,
    path: Path,
    graph: DeployableModel,
    example: tuple[Tensor, ...],
) -> Parity:
    """Run the exported artifact alongside ``graph`` across ``exporter.verify_batches(...)``.

    Raises:
        ExportError: On runtime failure, output count/shape/dtype mismatch, non-finite values, or tolerance violation.
    """
    runnable = exporter.load(path)
    written_batch = int(example[0].shape[BATCH_AXIS])
    batches = exporter.verify_batches(written_batch)
    if not batches or not all(type(size) is int and size >= 1 for size in batches):
        raise ExportError(
            f"{type(exporter).__name__}.verify_batches() must return a non-empty tuple of positive ints, "
            f"got {batches!r}.",
        )
    worst_ratio = 0.0
    worst_diff = 0.0
    worst_batch = batches[0]
    worst_output = graph.output_names[0]

    for batch_size in batches:
        given = example if batch_size == written_batch else _resize_batch(example, batch_size)
        with torch.no_grad():
            expected = as_outputs(graph(*given))
        try:
            actual = tuple(item.detach().cpu() for item in runnable(given))
        except ExportError:
            raise
        except Exception as exc:
            raise ExportError(f"Failed to run '{path.name}' at batch size {batch_size}: {exc}") from exc

        _check_shapes(path, graph.output_names, actual, expected, batch_size=batch_size)
        _check_dtypes(path, graph.output_names, actual, expected, batch_size=batch_size)
        _check_finite(path, graph.output_names, actual, expected, batch_size=batch_size)
        for name, produced, reference in zip(graph.output_names, actual, expected, strict=True):
            if reference.numel() == 0:
                continue
            if not reference.is_floating_point():
                if not torch.equal(produced, reference):
                    raise ExportError(
                        f"Verification failed for '{path.name}' output '{name}' at batch size {batch_size}: "
                        f"{reference.dtype} values must match exactly."
                    )
                continue
            ref_vals = reference.double().flatten()
            gap = (produced.double().flatten() - ref_vals).abs()
            allowance = exporter.atol + exporter.rtol * ref_vals.abs()
            ratio = torch.where(gap > 0, gap / allowance, torch.zeros_like(gap))
            index = int(ratio.argmax())
            current_ratio = float(ratio[index])
            if current_ratio > worst_ratio:
                worst_ratio = current_ratio
                worst_diff = float(gap[index])
                worst_batch = batch_size
                worst_output = name

    parity = Parity(
        batches=batches,
        max_diff=worst_diff,
        allowance_used=worst_ratio,
        atol=exporter.atol,
        rtol=exporter.rtol,
    )
    if not parity.within_tolerance:
        raise ExportError(
            f"Verification failed for '{path.name}' output '{worst_output}' at batch size {worst_batch}: "
            f"max_diff={parity.max_diff:.3e} ({parity.allowance_used:.2f}x tolerance; "
            f"atol={exporter.atol}, rtol={exporter.rtol}).",
        )
    return parity


def _resize_batch(example: tuple[Tensor, ...], batch_size: int) -> tuple[Tensor, ...]:
    resized: list[Tensor] = []
    for tensor in example:
        current = int(tensor.shape[BATCH_AXIS])
        if batch_size <= current:
            resized.append(tensor[:batch_size])
        else:
            repeats = (batch_size + current - 1) // current
            resized.append(tensor.repeat(repeats, *(1,) * (tensor.ndim - 1))[:batch_size])
    return tuple(resized)


def _check_shapes(
    path: Path,
    names: tuple[str, ...],
    actual: tuple[Tensor, ...],
    expected: tuple[Tensor, ...],
    *,
    batch_size: int,
) -> None:
    if len(actual) != len(expected):
        raise ExportError(
            f"'{path.name}' returned {len(actual)} output(s) at batch size {batch_size}, "
            f"expected {len(expected)} ({', '.join(names)}).",
        )
    for name, produced, reference in zip(names, actual, expected, strict=True):
        if produced.shape != reference.shape:
            raise ExportError(
                f"'{path.name}' output '{name}' has shape {tuple(produced.shape)} at batch size {batch_size}, "
                f"expected {tuple(reference.shape)}.",
            )


def _check_dtypes(
    path: Path,
    names: tuple[str, ...],
    actual: tuple[Tensor, ...],
    expected: tuple[Tensor, ...],
    *,
    batch_size: int,
) -> None:
    for name, produced, reference in zip(names, actual, expected, strict=True):
        if produced.dtype != reference.dtype:
            raise ExportError(
                f"'{path.name}' output '{name}' has dtype {produced.dtype} at batch size {batch_size}, "
                f"expected {reference.dtype}.",
            )


def _check_finite(
    path: Path,
    names: tuple[str, ...],
    actual: tuple[Tensor, ...],
    expected: tuple[Tensor, ...],
    *,
    batch_size: int,
) -> None:
    for name, produced, reference in zip(names, actual, expected, strict=True):
        for source, values in ((path.name, produced), ("source model", reference)):
            invalid = int((~torch.isfinite(values)).sum())
            if invalid:
                raise ExportError(
                    f"{source} produced {invalid}/{values.numel()} non-finite value(s) "
                    f"for output '{name}' at batch size {batch_size}.",
                )
