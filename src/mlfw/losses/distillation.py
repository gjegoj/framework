"""Distances between aligned student and teacher predictions or features."""

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import ConfigError, ModelError
from mlfw.losses.registry import loss_registry


class DistillationLoss(nn.Module, ABC):
    """Framework extension point for losses comparing aligned student and teacher tensors."""

    @abstractmethod
    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        """Return a scalar loss given matching student and teacher tensors."""


def _validate_pair(student: Tensor, teacher: Tensor, *, context: str) -> None:
    if not student.is_floating_point() or not teacher.is_floating_point():
        raise ModelError(f"{context} requires floating-point tensors, got {student.dtype} and {teacher.dtype}.")
    if student.device != teacher.device:
        raise ModelError(f"{context} requires tensors on one device, got {student.device} and {teacher.device}.")
    if student.shape != teacher.shape or student.ndim not in (2, 4) or not student.numel():
        raise ModelError(
            f"{context} requires identical nonempty [B, C] or [B, C, H, W] shapes, "
            f"got {tuple(student.shape)} and {tuple(teacher.shape)}."
        )


@loss_registry.register("logit_kl")
class LogitKLLoss(DistillationLoss):
    """Temperature-scaled KL divergence from the teacher distribution to the student distribution.

    Args:
        mode (str): Task-supplied mode, one of ``multiclass``, ``binary`` or ``multilabel``.
        temperature (float): Positive divisor for both sets of raw logits. Defaults to 1.
    """

    def __init__(self, mode: str, temperature: float = 1.0) -> None:
        super().__init__()
        if mode not in ("multiclass", "binary", "multilabel"):
            raise ConfigError(f"LogitKLLoss mode must be 'multiclass', 'binary' or 'multilabel', got {mode!r}.")
        limits = torch.finfo(torch.float32)
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature <= 0
            or not limits.tiny <= temperature * temperature <= limits.max
        ):
            raise ConfigError(
                f"LogitKLLoss needs a positive temperature with a representable FP32 square, got {temperature!r}."
            )
        self.mode = mode
        self.temperature = float(temperature)

    def _log_probabilities(self, logits: Tensor) -> Tensor:
        scaled = logits.float() / self.temperature
        if self.mode == "multiclass":
            return F.log_softmax(scaled, dim=1)
        # Sum over the two Bernoulli outcomes, keeping each label independent.
        return F.logsigmoid(torch.stack((scaled, -scaled), dim=1))

    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        """Average KL over all samples, pixels and independent labels."""
        _validate_pair(student, teacher, context="LogitKLLoss")
        channels = student.shape[1]
        if self.mode == "multiclass" and channels < 2:
            raise ModelError("LogitKLLoss in multiclass mode requires at least two channels, got one.")
        if self.mode == "binary" and channels != 1:
            raise ModelError(f"LogitKLLoss in binary mode requires one channel, got {channels}.")
        with torch.autocast(device_type=student.device.type, enabled=False):
            pointwise = F.kl_div(
                self._log_probabilities(student),
                self._log_probabilities(teacher),
                reduction="none",
                log_target=True,
            )
            return pointwise.sum(dim=1).mean() * self.temperature**2


@loss_registry.register("cosine_distance")
class CosineDistanceLoss(DistillationLoss):
    """Average one minus cosine similarity between corresponding channel vectors."""

    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        _validate_pair(student, teacher, context="CosineDistanceLoss")
        with torch.autocast(device_type=student.device.type, enabled=False):
            # Bound the reciprocal norm so near-zero vectors retain finite FP16 gradients.
            student_unit = F.normalize(student.float(), dim=1, eps=1e-4)
            teacher_unit = F.normalize(teacher.float(), dim=1, eps=1e-4)
            return (1.0 - (student_unit * teacher_unit).sum(dim=1)).mean()
