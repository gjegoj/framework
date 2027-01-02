"""Contrastive loss contracts and in-batch objectives for ordered embeddings."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError
from mlfw.losses.registry import loss_registry

_MAX_LEARNABLE_SCALE = 100.0
_MIN_LEARNABLE_TEMPERATURE = 1.0 / _MAX_LEARNABLE_SCALE
_MAX_LOG_SCALE = math.log(_MAX_LEARNABLE_SCALE)


class ContrastiveLoss(nn.Module, ABC):
    """Compare ordered batches of embeddings, one [B, D] tensor per position in the group."""

    uses_in_batch_negatives: ClassVar[bool] = False
    """Set to True when other rows supply negatives and singleton batches are invalid."""

    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        """Check the group size, dimension and origin. Only named inputs can encode distinct roles.

        Direct Python calls may leave the count or origin unknown until the inputs are resolved."""

    @abstractmethod
    def forward(self, *embeddings: Tensor) -> Tensor:
        """Return a scalar mean given one [B, D] tensor per group position."""


@loss_registry.register("nt_xent")
class NTXentLoss(ContrastiveLoss):
    """Normalized Temperature-scaled Cross-Entropy (SimCLR) over paired view embeddings.

    Treats the matching view from the same sample as positive and all other ``2B - 2`` views
    in the batch as negatives, excluding self-similarity on the diagonal.

    Args:
        temperature (float): Positive scaling temperature ``T`` (fixed; not trainable).
    """

    uses_in_batch_negatives = True

    def __init__(self, temperature: float) -> None:
        super().__init__()
        self.temperature = _validate_temperature(temperature, context="NTXentLoss")

    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        if num_embeddings not in (None, 2):
            raise ConfigError("NTXentLoss requires two aligned embeddings per row.")
        if embedding_dim < 2:
            raise ConfigError("NTXentLoss requires embedding_dim >= 2.")

    def forward(self, *embeddings: Tensor) -> Tensor:
        """Compute NT-Xent loss over two paired view embedding batches ``(B, D)``."""
        first, second = _pair_embeddings(embeddings, context="NTXentLoss")
        with torch.autocast(device_type=first.device.type, enabled=False):
            first_unit = _normalize_embeddings(first)
            second_unit = _normalize_embeddings(second)
            batch_size = first_unit.shape[0]
            # Interleave pairs as (u_0, v_0, u_1, v_1, ...) so each row's positive is at index ^ 1.
            combined = torch.stack((first_unit, second_unit), dim=1).flatten(0, 1)
            logits = (combined @ combined.T) * (1.0 / self.temperature)
            logits.fill_diagonal_(-torch.inf)
            targets = torch.arange(2 * batch_size, device=combined.device) ^ 1
            return F.cross_entropy(logits, targets)


@loss_registry.register("info_nce")
class InfoNCELoss(ContrastiveLoss):
    """Symmetric InfoNCE (CLIP-style) cross-entropy between two view embedding batches.

    Computes ``0.5 * (CE(S, arange(B)) + CE(S^T, arange(B)))`` over cosine similarities
    between the two view groups (``B - 1`` negatives per anchor).

    Args:
        temperature (float): Positive initial (or fixed) temperature ``T``. Must be ``>= 0.01``
            when ``learnable_temperature=True`` so the initial scale respects the ``100`` cap.
        learnable_temperature (bool): Whether to optimize ``log_scale`` (clamped at ``log(100)``).
            Defaults to ``False``.
    """

    uses_in_batch_negatives = True

    def __init__(self, temperature: float, learnable_temperature: bool = False) -> None:
        super().__init__()
        validated_temperature = _validate_temperature(
            temperature,
            min_value=_MIN_LEARNABLE_TEMPERATURE if learnable_temperature else None,
            context="InfoNCELoss",
        )
        self.log_scale: nn.Parameter | None
        if learnable_temperature:
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / validated_temperature), dtype=torch.float32))
        else:
            self.log_scale = None
            self.temperature = validated_temperature

    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        if num_embeddings not in (None, 2):
            raise ConfigError("InfoNCELoss requires two aligned embeddings per row.")
        if embedding_dim < 2:
            raise ConfigError("InfoNCELoss requires embedding_dim >= 2.")

    def forward(self, *embeddings: Tensor) -> Tensor:
        """Compute symmetric InfoNCE loss over two paired view embedding batches ``(B, D)``."""
        first, second = _pair_embeddings(embeddings, context="InfoNCELoss")
        with torch.autocast(device_type=first.device.type, enabled=False):
            first_unit = _normalize_embeddings(first)
            second_unit = _normalize_embeddings(second)
            scale: Tensor | float = (
                self.log_scale.float().clamp(max=_MAX_LOG_SCALE).exp()
                if self.log_scale is not None
                else 1.0 / self.temperature
            )
            logits = (first_unit @ second_unit.T) * scale
            targets = torch.arange(first_unit.shape[0], device=first_unit.device)
            return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


@loss_registry.register("siglip")
class SigLIPLoss(ContrastiveLoss):
    """Pairwise sigmoid contrastive loss (SigLIP, Zhai et al., ICCV 2023) over aligned view embeddings.

    Computes ``-logsigmoid(labels * (S * scale + bias)).sum() / B`` where ``labels`` is ``+1`` on the
    diagonal and ``-1`` off-diagonal over cosine similarities ``S`` between the two view groups.

    Args:
        temperature (float): Positive initial (or fixed) temperature ``T``. Must be ``>= 0.01``
            when ``learnable_temperature=True`` so the initial scale respects the ``100`` cap.
            Defaults to ``0.1``.
        bias (float): Finite initial (or fixed) logit bias. Defaults to ``-10.0``.
        learnable_temperature (bool): Whether to optimize ``log_scale`` (clamped at ``log(100)``).
            Defaults to ``True``.
        learnable_bias (bool): Whether to optimize ``bias``. Defaults to ``True``.
    """

    uses_in_batch_negatives = True

    def __init__(
        self,
        temperature: float = 0.1,
        bias: float = -10.0,
        learnable_temperature: bool = True,
        learnable_bias: bool = True,
    ) -> None:
        super().__init__()
        validated_temperature = _validate_temperature(
            temperature,
            min_value=_MIN_LEARNABLE_TEMPERATURE if learnable_temperature else None,
            context="SigLIPLoss",
        )
        if not math.isfinite(bias):
            raise ConfigError(f"SigLIPLoss.bias must be a finite number, got {bias!r}.")
        self.log_scale: nn.Parameter | None
        if learnable_temperature:
            self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / validated_temperature), dtype=torch.float32))
        else:
            self.log_scale = None
            self.temperature = validated_temperature
        self.bias: nn.Parameter | None
        if learnable_bias:
            self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float32))
        else:
            self.bias = None
            self.fixed_bias = float(bias)

    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        if num_embeddings not in (None, 2):
            raise ConfigError("SigLIPLoss requires two aligned embeddings per row.")
        if embedding_dim < 2:
            raise ConfigError("SigLIPLoss requires embedding_dim >= 2.")

    def forward(self, *embeddings: Tensor) -> Tensor:
        """Compute SigLIP loss over two paired view embedding batches ``(B, D)``."""
        first, second = _pair_embeddings(embeddings, context="SigLIPLoss")
        with torch.autocast(device_type=first.device.type, enabled=False):
            first_unit = _normalize_embeddings(first)
            second_unit = _normalize_embeddings(second)
            scale: Tensor | float = (
                self.log_scale.float().clamp(max=_MAX_LOG_SCALE).exp()
                if self.log_scale is not None
                else 1.0 / self.temperature
            )
            bias_val: Tensor | float = self.bias.float() if self.bias is not None else self.fixed_bias
            logits = (first_unit @ second_unit.T) * scale + bias_val
            labels = 2.0 * torch.eye(first_unit.shape[0], device=first_unit.device, dtype=torch.float32) - 1.0
            return -F.logsigmoid(labels * logits).sum() / first_unit.shape[0]


@loss_registry.register("triplet_margin")
class TripletMarginLoss(ContrastiveLoss):
    """Separate an anchor from a negative by at least the positive distance plus a margin.

    Args:
        margin (float): Positive minimum gap between negative and positive distances.
        distance_function (Callable[[Tensor, Tensor], Tensor] | None): Distance per row, shape [B].
            Defaults to PyTorch's Euclidean distance. Supply nn.PairwiseDistance to change p or eps.
        swap (bool): Also compare the negative with the positive and use the smaller distance.
    """

    def __init__(
        self,
        margin: float = 1.0,
        *,
        distance_function: Callable[[Tensor, Tensor], Tensor] | None = None,
        swap: bool = False,
    ) -> None:
        super().__init__()
        _validate_positive(margin, name="TripletMarginLoss.margin")
        if distance_function is not None and not callable(distance_function):
            raise ConfigError("TripletMarginLoss.distance_function must be callable.")
        if isinstance(distance_function, nn.PairwiseDistance):
            _validate_positive(distance_function.norm, name="PairwiseDistance.p")
            _validate_positive(distance_function.eps, name="PairwiseDistance.eps", allow_zero=True)
            if distance_function.keepdim:
                raise ConfigError(
                    "TripletMarginLoss requires PairwiseDistance(keepdim=False) for one distance per row."
                )
        self.margin = float(margin)
        self.distance_function = distance_function
        self.swap = swap

    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        if named is False or num_embeddings not in (None, 3):
            raise ConfigError("TripletMarginLoss requires three named images in anchor, positive, negative order.")

    def forward(self, *embeddings: Tensor) -> Tensor:
        """Compute the mean margin loss for aligned anchor, positive and negative batches."""
        if len(embeddings) != 3 or not all(isinstance(t, Tensor) for t in embeddings):
            raise DataError("TripletMarginLoss requires three embedding tensors.")
        anchor, positive, negative = embeddings
        if (
            anchor.ndim != 2
            or 0 in anchor.shape
            or any(
                t.shape != anchor.shape or t.device != anchor.device or not t.is_floating_point() for t in embeddings
            )
        ):
            raise DataError("TripletMarginLoss requires matching nonempty floating-point [B, D] tensors on one device.")
        with torch.autocast(device_type=anchor.device.type, enabled=False):
            losses = F.triplet_margin_with_distance_loss(
                anchor.float(),
                positive.float(),
                negative.float(),
                distance_function=self.distance_function,
                margin=self.margin,
                swap=self.swap,
                reduction="none",
            )
            if losses.shape != (anchor.shape[0],):
                raise DataError("TripletMarginLoss.distance_function must return one distance per row, shape [B].")
            return losses.mean()


def _validate_positive(value: float, *, name: str, allow_zero: bool = False) -> None:
    """Check numeric options that native losses may silently accept outside their domain."""
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        kind = "nonnegative" if allow_zero else "positive"
        raise ConfigError(f"{name} must be a finite {kind} number, got {value!r}.")


def _validate_temperature(
    temperature: float,
    *,
    min_value: float | None = None,
    context: str,
) -> float:
    _validate_positive(temperature, name=f"{context}.temperature")
    value = float(temperature)
    if min_value is not None and value < min_value:
        raise ConfigError(
            f"{context}: temperature must be >= {min_value} when learnable_temperature=True "
            f"(maximum scale is {_MAX_LEARNABLE_SCALE:g}), got {temperature!r}.",
        )
    reciprocal = torch.tensor(1.0 / value, dtype=torch.float32).item()
    if not math.isfinite(reciprocal) or reciprocal <= 0.0:
        raise ConfigError(
            f"{context}: temperature must have a finite positive float32 reciprocal (1 / temperature), "
            f"got {temperature!r}.",
        )
    return value


def _pair_embeddings(embeddings: tuple[Tensor, ...], *, context: str) -> tuple[Tensor, Tensor]:
    if len(embeddings) != 2 or not all(isinstance(t, Tensor) for t in embeddings):
        raise DataError(f"{context} requires two embedding tensors as positional arguments.")
    first, second = embeddings
    if not first.is_floating_point() or not second.is_floating_point():
        raise DataError(
            f"{context} requires floating-point embeddings, got dtypes {first.dtype} and {second.dtype}.",
        )
    if first.ndim != 2 or second.ndim != 2 or first.shape != second.shape:
        raise DataError(
            f"{context} requires two 2D embedding tensors of identical shape (B, D), "
            f"got {tuple(first.shape)} and {tuple(second.shape)}.",
        )
    if first.device != second.device:
        raise DataError(
            f"{context} requires both embedding tensors on the same device, got {first.device} and {second.device}.",
        )
    batch_size, embedding_dim = first.shape
    if batch_size < 2:
        raise DataError(
            f"{context} requires at least 2 samples per batch for in-batch negatives, got batch size {batch_size}.",
        )
    if embedding_dim < 2:
        raise DataError(
            f"{context} requires embedding dimension >= 2 for L2-normalized similarities, got {embedding_dim}.",
        )
    return first, second


def _normalize_embeddings(embeddings: Tensor) -> Tensor:
    # Cast to FP32 and zero-mask exact zero rows after normalization so 1/eps cannot overflow FP16 backward.
    values = embeddings.float()
    normalized = F.normalize(values, dim=1, eps=1e-12)
    nonzero = (values != 0).any(dim=1, keepdim=True)
    return torch.where(nonzero, normalized, 0.0)
