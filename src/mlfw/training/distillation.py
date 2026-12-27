"""Online comparisons between one student forward pass and a frozen teacher."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Self, cast

import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, ModelError, ModelOutput
from mlfw.tasks import TaskResult


class _FrozenTeacher:
    """Keep the teacher outside the registered module tree and share it with the EMA copy."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model.eval().requires_grad_(False)
        self._device: torch.device | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def to(self, device: torch.device) -> None:
        if self._device != device:
            self.model.to(device)
            self._device = device

    @torch.no_grad()
    def __call__(self, inputs: Mapping[str, Any], device: torch.device) -> ModelOutput:
        self.to(device)
        return cast(ModelOutput, self.model(inputs))


class DistillationTerm(nn.Module):
    """Select one student/teacher tensor pair and return its unweighted scalar distance.

    Args:
        student (Callable[[ModelOutput], Tensor]): Select the student tensor from its forward pass.
        teacher (Callable[[ModelOutput], Tensor]): Select the teacher tensor from its forward pass.
        loss (nn.Module): Distance between the aligned tensors.
        projection (nn.Module | None): Optional trainable mapping applied to the student tensor.
        weight (float): Positive multiplier for this distance in the total training loss.
    """

    def __init__(
        self,
        *,
        student: Callable[[ModelOutput], Tensor],
        teacher: Callable[[ModelOutput], Tensor],
        loss: nn.Module,
        projection: nn.Module | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ConfigError(f"Distillation term weight must be finite and positive, got {weight!r}.")
        self.student = student
        self.teacher = teacher
        self.loss = loss
        self.projection = projection
        self.weight = float(weight)

    def forward(self, student_output: ModelOutput, teacher_output: ModelOutput) -> Tensor:
        """Project under the current precision policy and compare matching tensors in FP32."""
        student = self.student(student_output)
        teacher = self.teacher(teacher_output)
        if self.projection is not None:
            student = self.projection(student)
        if not isinstance(student, Tensor) or not isinstance(teacher, Tensor):
            raise ModelError(f"Expected two tensors, got {type(student).__name__} and {type(teacher).__name__}.")
        if not student.is_floating_point() or not teacher.is_floating_point():
            raise ModelError(f"Expected floating-point tensors, got {student.dtype} and {teacher.dtype}.")
        if student.device != teacher.device:
            raise ModelError(f"Expected tensors on one device, got {student.device} and {teacher.device}.")
        if student.ndim not in (2, 4) or student.shape != teacher.shape or not student.numel():
            raise ModelError(
                f"Expected matching nonempty [B,C] or [B,C,H,W] tensors, got student {tuple(student.shape)} "
                f"and teacher {tuple(teacher.shape)}."
            )
        with torch.autocast(device_type=student.device.type, enabled=False):
            value = self.loss(student.float(), teacher.float())
        if not isinstance(value, Tensor) or value.ndim != 0:
            actual = f"shape {tuple(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
            raise ModelError(f"Expected a scalar loss from {type(self.loss).__name__}, got {actual}.")
        return value


class Distillation(nn.Module):
    """Run one frozen teacher per training batch and sum the named, independently weighted distances.

    Args:
        teacher (nn.Module): Prepared teacher with its trained weights.
        terms (Mapping[str, DistillationTerm]): Comparisons keyed by their log and checkpoint names.
    """

    def __init__(
        self,
        *,
        teacher: nn.Module,
        terms: Mapping[str, DistillationTerm],
    ) -> None:
        super().__init__()
        if not terms:
            raise ConfigError("Distillation requires at least one term.")
        for name in terms:
            if not name.strip() or "." in name or "/" in name or name == "loss":
                raise ConfigError(f"Invalid or reserved distillation term name {name!r}.")
        try:
            # Optimizers restore moments by position even when checkpoint weights are keyed by term name.
            self.terms = nn.ModuleDict(dict(sorted(terms.items())))
        except KeyError as exc:
            raise ConfigError(f"Invalid distillation term name: {exc}") from exc
        self._teacher = _FrozenTeacher(teacher)

    def forward(self, student_output: ModelOutput, inputs: Mapping[str, Any]) -> TaskResult:
        """Return the weighted total with gradients and the detached unweighted terms for logging."""
        reference = next(iter((student_output.outputs or student_output.features).values()), None)
        if not isinstance(reference, Tensor):
            raise ModelError("Distillation requires at least one student output or feature tensor.")
        teacher_output = self._teacher(inputs, reference.device)
        logs: dict[str, float | Tensor] = {}
        total: Tensor | None = None
        for name, module in self.terms.items():
            term = cast(DistillationTerm, module)
            try:
                value: Tensor = term(student_output, teacher_output)
            except KeyError as exc:
                raise ModelError(f"distillation.terms.{name}: missing output or feature {exc}.") from exc
            except ModelError as exc:
                raise ModelError(f"distillation.terms.{name}: {exc}") from exc
            logs[name] = value.detach()
            weighted = value * term.weight
            total = weighted if total is None else total + weighted
        assert total is not None
        return TaskResult(loss=total, logs=logs)

    def teardown(self) -> None:
        """Release accelerator memory held outside the Lightning module tree after fit."""
        self._teacher.to(torch.device("cpu"))
