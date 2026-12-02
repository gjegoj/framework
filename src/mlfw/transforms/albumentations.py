"""Albumentations pipeline wrapper and declarative preprocessing metadata extraction."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import albumentations
import numpy as np

from mlfw.core import PreprocessInfo


def _to_float_tuple(value: Any) -> tuple[float, ...] | None:
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(float(v) for v in value)
    return None


def _extract_spatial_size(step: Any) -> tuple[int, int] | None:
    size = getattr(step, "size", None)
    if isinstance(size, Sequence) and len(size) == 2 and all(isinstance(v, int) for v in size):
        return (int(size[0]), int(size[1]))
    height = getattr(step, "height", None)
    width = getattr(step, "width", None)
    if isinstance(height, int) and isinstance(width, int):
        return (height, width)
    min_height = getattr(step, "min_height", None)
    min_width = getattr(step, "min_width", None)
    if isinstance(min_height, int) and isinstance(min_width, int):
        return (min_height, min_width)
    return None


def _iter_leaf_transforms(steps: Sequence[Any]) -> Iterator[Any]:
    """Yield leaf transforms, recursing into deterministic containers (`Compose` or `Sequential(p=1)`)."""
    for step in steps:
        is_deterministic_container = isinstance(step, albumentations.Compose) or (
            isinstance(step, albumentations.Sequential) and step.p == 1.0
        )
        if is_deterministic_container:
            yield from _iter_leaf_transforms(step.transforms)
        else:
            yield step


def extract_preprocess_info(steps: Sequence[Any]) -> PreprocessInfo:
    """Derive PreprocessInfo from explicit transform instances without dummy pixel probes."""
    image_size: tuple[int, int] | None = None
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    channels: int | None = None

    for step in _iter_leaf_transforms(steps):
        spatial = _extract_spatial_size(step)
        if spatial is not None:
            image_size = spatial
        if isinstance(step, albumentations.Normalize):
            raw_mean = getattr(step, "mean", None)
            raw_std = getattr(step, "std", None)
            step_mean = _to_float_tuple(raw_mean)
            step_std = _to_float_tuple(raw_std)
            if step_mean is not None and step_std is not None:
                mean = step_mean
                std = step_std
                if isinstance(raw_mean, Sequence) and not isinstance(raw_mean, (str, bytes)):
                    channels = len(step_mean)

    return PreprocessInfo(image_size=image_size, mean=mean, std=std, channels=channels)


class AlbumentationsPipeline:
    """Composes native/custom Albumentations steps over an image and optional mask keys."""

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
        if len(self.mask_keys) > 1:
            compose_kwargs["additional_targets"] = {key: "mask" for key in self.mask_keys[1:]}
        if seed is not None:
            compose_kwargs["seed"] = seed

        self._compose = albumentations.Compose(self.steps, **compose_kwargs)
        self._preprocess = extract_preprocess_info(self.steps)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"image": sample[self.image_key]}
        if self.mask_keys:
            return self._call_named_masks(sample, payload)
        if sample.get("masks"):
            return self._call_canonical_masks(sample, payload)

        transformed = self._compose(**payload)
        result = dict(sample)
        result[self.image_key] = transformed["image"]
        return result

    def _call_named_masks(self, sample: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        present_masks = [key for key in self.mask_keys if key in sample and sample[key] is not None]
        if present_masks:
            payload["mask"] = sample[present_masks[0]]
            for extra_key in present_masks[1:]:
                payload[extra_key] = sample[extra_key]

        transformed = self._compose(**payload)
        result = dict(sample)
        result[self.image_key] = transformed["image"]
        if present_masks:
            result[present_masks[0]] = transformed["mask"]
            for extra_key in present_masks[1:]:
                result[extra_key] = transformed[extra_key]
        return result

    def _call_canonical_masks(self, sample: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        masks = list(sample["masks"])
        if len(masks) == 1:
            payload["mask"] = masks[0]
            transformed = self._compose(**payload)
            result = dict(sample)
            result[self.image_key] = transformed["image"]
            result["masks"] = [transformed["mask"]]
            return result

        payload["masks"] = np.stack(masks, axis=0)
        transformed = self._compose(**payload)
        result = dict(sample)
        result[self.image_key] = transformed["image"]
        result["masks"] = [transformed["masks"][idx] for idx in range(len(masks))]
        return result

    def preprocess_info(self) -> PreprocessInfo | None:
        """Return preprocessing metadata derived declaratively from the pipeline steps."""
        return self._preprocess
