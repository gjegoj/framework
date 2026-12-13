"""Distributional and expectation losses for binned continuous regression."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.registry import loss_registry

_DEFAULT_SIGMA_RATIO = 0.75
_SQRT_2 = math.sqrt(2.0)


class BinnedRegressionLoss(nn.Module, ABC):
    """Compare ordered bin logits with exact continuous targets.

    The task supplies logits (B, D, K) and targets (B, D), with K bins for each of D outputs.
    Standalone calls also accept (B, K) and (B,). Only the loss decides which axes to reduce.

    Args:
        bin_centers (Tensor | Sequence[float]): Strictly increasing centers supplied by ``BinnedRegressionTask``.
    """

    bin_centers: Tensor

    def __init__(self, bin_centers: Tensor | Sequence[float]) -> None:
        super().__init__()
        centers = as_bin_centers(bin_centers, context=type(self).__name__)
        self.register_buffer("bin_centers", centers, persistent=False)

    @abstractmethod
    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Return a scalar loss for logits (..., K) and continuous targets (...)."""

    def _prepare_targets(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Check the bin axis and matching leading dimensions before any broadcasting or flattening."""
        num_bins = self.bin_centers.numel()
        if outputs.ndim < 2 or outputs.shape[-1] != num_bins:
            raise DataError(f"{type(self).__name__}: expected logits (..., {num_bins}), got {tuple(outputs.shape)}.")
        if targets.shape != outputs.shape[:-1]:
            raise DataError(
                f"{type(self).__name__}: expected targets {tuple(outputs.shape[:-1])}, got {tuple(targets.shape)}."
            )
        return targets.to(device=outputs.device, dtype=torch.float32)


@loss_registry.register("two_hot")
class TwoHotLoss(BinnedRegressionLoss):
    """Cross-entropy against linearly interpolated two-hot targets over ordered bin centers."""

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Interpolate the log probabilities of the two neighboring bins for each value."""
        values = self._prepare_targets(outputs, targets)
        centers = self.bin_centers.to(device=outputs.device, dtype=torch.float32)
        clamped = values.clamp(centers[0], centers[-1])

        upper = torch.searchsorted(centers, clamped).clamp(1, centers.numel() - 1)
        lower = upper - 1
        gap = centers[upper] - centers[lower]
        weight_upper = ((clamped - centers[lower]) / gap).clamp(0.0, 1.0)
        weight_lower = 1.0 - weight_upper

        log_probs = F.log_softmax(outputs.float(), dim=-1)
        lower_log_prob = log_probs.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
        upper_log_prob = log_probs.gather(-1, upper.unsqueeze(-1)).squeeze(-1)
        return -(weight_lower * lower_log_prob + weight_upper * upper_log_prob).mean()


@loss_registry.register("hl_gauss")
class HLGaussLoss(BinnedRegressionLoss):
    """Histogram Loss with Gaussian CDF smoothing (Imani & White 2018; Farebrother et al. 2024).

    Args:
        bin_centers (Tensor | Sequence[float]): Strictly increasing bin centers (injected by ``BinnedRegressionTask``).
        sigma (float | None): Gaussian smoothing width in target units; defaults to ``0.75 * median(bin_width)``.
    """

    _bin_edges: Tensor

    def __init__(self, bin_centers: Tensor | Sequence[float], sigma: float | None = None) -> None:
        super().__init__(bin_centers)
        centers = self.bin_centers
        edges = _build_bin_edges(centers)

        if sigma is None:
            resolved_sigma = _DEFAULT_SIGMA_RATIO * float((centers[1:] - centers[:-1]).median().item())
        elif isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma <= 0.0:
            raise ConfigError(f"HLGaussLoss: 'sigma' must be a finite positive number, got {sigma!r}.")
        else:
            resolved_sigma = float(sigma)

        self.sigma = resolved_sigma
        self.register_buffer("_bin_edges", edges, persistent=False)

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Fit one Gaussian histogram per output coordinate."""
        values = self._prepare_targets(outputs, targets).reshape(-1, 1)
        centers = self.bin_centers.to(device=outputs.device, dtype=torch.float32)
        edges = self._bin_edges.to(device=outputs.device, dtype=torch.float32)
        clamped = values.clamp(centers[0], centers[-1])

        # Direct erf differences cancel the 0.5 factor on normalization and avoid float32 cancellation near 0.
        standardized = (edges - clamped) / (_SQRT_2 * self.sigma)
        erf_values = torch.erf(standardized)
        probs = (erf_values[:, 1:] - erf_values[:, :-1]).clamp_min(0.0)
        total = probs.sum(dim=1, keepdim=True)
        uniform = ((edges[1:] - edges[:-1]) / (edges[-1] - edges[0])).unsqueeze(0)
        target_distribution = torch.where(total > 1e-12, probs / total.clamp_min(1e-12), uniform)
        return F.cross_entropy(outputs.reshape(-1, centers.numel()).float(), target_distribution)


@loss_registry.register("expectation")
class ExpectationLoss(BinnedRegressionLoss):
    """Distance between the expected value of bin logits and the exact continuous target.

    Args:
        bin_centers (Tensor | Sequence[float]): Strictly increasing bin centers (injected by ``BinnedRegressionTask``).
        distance (nn.Module | None): Regression loss comparing decoded values and targets with the same shape.
            Defaults to ``L1Loss``.
    """

    def __init__(self, bin_centers: Tensor | Sequence[float], distance: nn.Module | None = None) -> None:
        super().__init__(bin_centers)
        if distance is not None and not isinstance(distance, nn.Module):
            raise ConfigError(
                f"ExpectationLoss: 'distance' must be a torch.nn.Module or None, got {type(distance).__name__}.",
            )
        self.distance: nn.Module = distance if distance is not None else nn.L1Loss()

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute ``distance(expected_bin_value(outputs, bin_centers), targets)`` in ``float32``."""
        values = self._prepare_targets(outputs, targets)
        predicted = expected_bin_value(outputs, self.bin_centers)
        result: Tensor = self.distance(predicted, values)
        return result


def as_bin_centers(bin_centers: Tensor | Sequence[float], *, context: str) -> Tensor:
    """Validate strictly increasing finite bin centers and return a 1D ``float32`` tensor.

    Args:
        bin_centers (Tensor | Sequence[float]): Ordered bin center values (at least 2, strictly increasing in
            ``float32``).
        context (str): Calling component label used in error messages.
    """
    if isinstance(bin_centers, Tensor):
        if bin_centers.ndim != 1 or bin_centers.dtype is torch.bool or bin_centers.is_complex():
            raise ConfigError(
                f"{context}: 'bin_centers' must be a 1D numeric tensor, "
                f"got shape {tuple(bin_centers.shape)} ({bin_centers.dtype}).",
            )
        centers = bin_centers.detach().to(device="cpu", dtype=torch.float32).clone()
    else:
        if isinstance(bin_centers, (str, bytes, bytearray)) or not isinstance(bin_centers, Sequence):
            raise ConfigError(
                f"{context}: 'bin_centers' must be a sequence of numbers, got {type(bin_centers).__name__}.",
            )
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in bin_centers):
            raise ConfigError(f"{context}: 'bin_centers' entries must be finite numbers.")
        centers = torch.tensor(list(bin_centers), dtype=torch.float32)

    if centers.numel() < 2:
        raise ConfigError(f"{context}: 'bin_centers' requires at least 2 bins, got {centers.numel()}.")
    if not bool(torch.isfinite(centers).all()):
        raise ConfigError(f"{context}: 'bin_centers' contains non-finite or float32-overflowing values.")
    if not bool((centers[1:] > centers[:-1]).all()):
        raise ConfigError(f"{context}: 'bin_centers' must be strictly increasing in float32 precision.")
    return centers


def expected_bin_value(logits: Tensor, bin_centers: Tensor) -> Tensor:
    """Compute FP32 expected values from bin logits ``(..., K)`` and bin centers ``(K,)``.

    Uses elementwise multiply + sum rather than ``@`` so ``torch.autocast`` cannot downcast the reduction.
    """
    centers = bin_centers.to(device=logits.device, dtype=torch.float32)
    probabilities = logits.float().softmax(dim=-1)
    return (probabilities * centers).sum(dim=-1)


def _build_bin_edges(centers: Tensor) -> Tensor:
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    left_edge = centers[0:1] - 0.5 * (centers[1:2] - centers[0:1])
    right_edge = centers[-1:] + 0.5 * (centers[-1:] - centers[-2:-1])
    edges = torch.cat([left_edge, midpoints, right_edge])
    if not bool(torch.isfinite(edges).all() and (edges[1:] > edges[:-1]).all()):
        raise ConfigError("HLGaussLoss: 'bin_centers' cannot form finite strictly increasing bin edges in float32.")
    return edges
