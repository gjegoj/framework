"""Albumentations pipeline over `Sample` supporting single, shared, and per-input image transforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import albumentations
import numpy as np

from mlfw.core import ConfigError, Sample
from mlfw.transforms.registry import transform_registry


def _normalize_inputs(inputs: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if inputs is None:
        return None
    keys = (inputs,) if isinstance(inputs, str) else tuple(inputs)
    if not keys:
        raise ConfigError("AlbumentationsPipeline: 'inputs' cannot be empty.")
    if len(set(keys)) != len(keys):
        raise ConfigError(f"AlbumentationsPipeline: duplicate input names in {list(keys)}.")
    return keys


@transform_registry.register("albumentations")
class AlbumentationsPipeline:
    """Applies Albumentations steps to one or more image inputs and their aligned mask targets."""

    def __init__(
        self,
        steps: Sequence[Any],
        *,
        inputs: str | Sequence[str] | None = None,
        masks: Sequence[str] = (),
        seed: int | None = None,
    ) -> None:
        self.steps = list(steps)
        self.inputs = _normalize_inputs(inputs)
        self.masks = tuple(dict.fromkeys(masks))
        self.seed = seed

        active_inputs = self.inputs or ("image",)
        self._primary_input = active_inputs[0]
        self._extra_inputs: tuple[tuple[str, str], ...] = tuple(
            (key, f"__image_{idx}") for idx, key in enumerate(active_inputs[1:], start=1)
        )

        compose_kwargs: dict[str, Any] = {"telemetry": False}
        if self._extra_inputs:
            compose_kwargs["additional_targets"] = {alias: "image" for _, alias in self._extra_inputs}
        if seed is not None:
            compose_kwargs["seed"] = seed
        self._compose = albumentations.Compose(self.steps, **compose_kwargs)

    def bind(
        self,
        image_inputs: Sequence[str],
        masks_by_image: Mapping[str, Sequence[str]] | None = None,
    ) -> AlbumentationsPipeline:
        """Bind this pipeline to declared dataset image inputs and their associated mask targets."""
        available = tuple(image_inputs)
        if self.inputs is None:
            if not available:
                raise ConfigError("AlbumentationsPipeline requires at least one image input in data.inputs.")
            resolved_inputs = available
        else:
            unknown = [key for key in self.inputs if key not in available]
            if unknown:
                raise ConfigError(
                    f"AlbumentationsPipeline references unknown or non-image input(s) {unknown}; "
                    f"available image inputs: {list(available)}.",
                )
            resolved_inputs = self.inputs

        if self.masks:
            resolved_masks = self.masks
        else:
            mask_map = masks_by_image or {}
            resolved_masks = tuple(dict.fromkeys(mask for key in resolved_inputs for mask in mask_map.get(key, ())))

        return AlbumentationsPipeline(self.steps, inputs=resolved_inputs, masks=resolved_masks, seed=self.seed)

    def __call__(self, sample: Sample) -> Sample:
        if self._primary_input not in sample.inputs:
            return sample

        payload: dict[str, Any] = {"image": sample.inputs[self._primary_input]}
        present_extra = [(key, alias) for key, alias in self._extra_inputs if key in sample.inputs]
        for key, alias in present_extra:
            payload[alias] = sample.inputs[key]

        present_masks = [key for key in self.masks if key in sample.targets]
        if present_masks:
            payload["masks"] = np.stack([sample.targets[key] for key in present_masks], axis=0)

        transformed = self._compose(**payload)
        next_inputs = dict(sample.inputs)
        next_inputs[self._primary_input] = transformed["image"]
        for key, alias in present_extra:
            next_inputs[key] = transformed[alias]

        next_targets = dict(sample.targets)
        if present_masks:
            for idx, key in enumerate(present_masks):
                next_targets[key] = transformed["masks"][idx]
        return Sample(inputs=next_inputs, targets=next_targets, meta=sample.meta)
