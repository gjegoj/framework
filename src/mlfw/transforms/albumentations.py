"""Albumentations pipeline over `Sample`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import albumentations
import numpy as np

from mlfw.core import Sample


class AlbumentationsPipeline:
    """Applies Albumentations steps to one named image input and its aligned mask targets."""

    def __init__(
        self,
        steps: Sequence[Any],
        *,
        image_key: str = "image",
        mask_keys: Sequence[str] = (),
        seed: int | None = None,
    ) -> None:
        self.steps = list(steps)
        self.image_key = image_key
        self.mask_keys = tuple(mask_keys)
        self.seed = seed

        compose_kwargs: dict[str, Any] = {"telemetry": False}
        if seed is not None:
            compose_kwargs["seed"] = seed
        self._compose = albumentations.Compose(self.steps, **compose_kwargs)

    def bind(self, image_key: str, mask_keys: Sequence[str] = ()) -> AlbumentationsPipeline:
        """Return a pipeline bound to a specific image input key and aligned mask target keys."""
        return AlbumentationsPipeline(self.steps, image_key=image_key, mask_keys=mask_keys, seed=self.seed)

    def __call__(self, sample: Sample) -> Sample:
        if self.image_key not in sample.inputs:
            return sample

        payload: dict[str, Any] = {"image": sample.inputs[self.image_key]}
        present_masks = [key for key in self.mask_keys if key in sample.targets]
        if present_masks:
            payload["masks"] = np.stack([sample.targets[key] for key in present_masks], axis=0)

        transformed = self._compose(**payload)
        next_inputs = {**sample.inputs, self.image_key: transformed["image"]}
        next_targets = dict(sample.targets)
        if present_masks:
            for idx, key in enumerate(present_masks):
                next_targets[key] = transformed["masks"][idx]
        return Sample(inputs=next_inputs, targets=next_targets, meta=sample.meta)
