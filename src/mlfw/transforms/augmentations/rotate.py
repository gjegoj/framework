"""Quarter-turn rotation augmentation that updates a task's orientation label."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from numbers import Real
from typing import Any, Literal

import albumentations
from albumentations.core.type_definitions import Targets

from mlfw.core import ConfigError, DataError, Sample
from mlfw.transforms.registry import transform_registry

RotationElement = Literal["e", "r90", "r180", "r270"]
_TURNS: dict[str, int] = {"e": 0, "r90": 1, "r180": 2, "r270": 3}


@transform_registry.register("Rotate90WithTarget")
class Rotate90WithTarget(albumentations.RandomRotate90):
    """Albumentations step that rotates images and masks and updates a counterclockwise quarter-turn label.

    Args:
        task (str): Task name in ``sample.targets`` whose quarter-turn index (``0..3``) is updated.
        p (float): Probability of applying the transform. Defaults to ``1.0``.
        group_element (RotationElement | None): Optional fixed rotation element (``"e"``, ``"r90"``,
            ``"r180"``, ``"r270"``).
        group_elements (Sequence[RotationElement] | None): Optional subset of rotation elements to
            sample from.
    """

    _targets = (*albumentations.RandomRotate90._targets, Targets.USER_DATA)

    def __init__(
        self,
        task: str,
        p: float = 1.0,
        group_element: RotationElement | None = None,
        group_elements: Sequence[RotationElement] | None = None,
    ) -> None:
        if not isinstance(task, str) or not task.strip():
            raise ConfigError(f"Rotate90WithTarget: 'task' must be a non-empty string, got {task!r}.")
        elements = tuple(group_elements) if group_elements is not None else None
        super().__init__(p=p, group_element=group_element, group_elements=elements)
        self.task = task

    def apply_to_user_data(
        self,
        data: Sample,
        group_element: str = "e",
        **params: Any,
    ) -> Sample:
        """Advance ``data.targets[self.task]`` by the sampled 90° turn count modulo 4."""
        del params
        if self.task not in data.targets:
            raise DataError(
                f"Rotate90WithTarget: missing target '{self.task}' in sample targets {sorted(data.targets)}.",
            )
        raw = data.targets[self.task]
        if raw is None or type(raw).__name__ == "NAType" or (isinstance(raw, Real) and math.isnan(raw)):
            return data
        if isinstance(raw, str):
            valid = raw.strip() in ("0", "1", "2", "3")
        else:
            valid = isinstance(raw, Real) and not isinstance(raw, bool) and raw in range(4)
        if not valid:
            raise DataError(
                f"Rotate90WithTarget: target '{self.task}' requires a quarter-turn count in 0..3, got {raw!r}."
            )
        return replace(data, targets={**data.targets, self.task: (int(raw) + _TURNS[group_element]) % 4})
