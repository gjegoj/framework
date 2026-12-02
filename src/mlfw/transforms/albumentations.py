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


def _one_of_spatial_size(step: Any) -> tuple[int, int] | None:
    branch_sizes = [_extract_spatial_size(branch) for branch in step.transforms]
    if branch_sizes and branch_sizes[0] is not None and all(size == branch_sizes[0] for size in branch_sizes):
        return branch_sizes[0]
    return None


def _sequential_spatial_size(step: Any) -> tuple[int, int] | None:
    size = None
    for child in step.transforms:
        child_size = _extract_spatial_size(child)
        if child_size is not None:
            size = child_size
        elif _invalidates_spatial_size(child):
            size = None
    return size


def _extract_spatial_size(step: Any) -> tuple[int, int] | None:
    if getattr(step, "p", 1.0) != 1.0:
        return None
    if isinstance(step, (albumentations.OneOf, albumentations.Sequential)):
        return _one_of_spatial_size(step) if isinstance(step, albumentations.OneOf) else _sequential_spatial_size(step)
    fixed_output_types = (
        albumentations.Resize,
        albumentations.RandomCrop,
        albumentations.CenterCrop,
        albumentations.RandomResizedCrop,
    )
    if not isinstance(step, fixed_output_types):
        return None

    size = getattr(step, "size", None)
    if isinstance(size, Sequence) and len(size) == 2 and all(isinstance(v, int) for v in size):
        return (int(size[0]), int(size[1]))
    height = getattr(step, "height", None)
    width = getattr(step, "width", None)
    if isinstance(height, int) and isinstance(width, int):
        return (height, width)
    return None


def _iter_leaf_transforms(steps: Sequence[Any]) -> Iterator[Any]:
    """Yield leaf transforms, recursing into deterministic containers (`Compose` or `Sequential(p=1)`)."""
    for step in steps:
        is_deterministic_container = (
            isinstance(step, (albumentations.Compose, albumentations.Sequential)) and step.p == 1.0
        )
        if is_deterministic_container:
            yield from _iter_leaf_transforms(step.transforms)
        else:
            yield step


def _invalidates_container_size(step: Any) -> bool:
    if isinstance(step, albumentations.Sequential) and step.p != 1.0:
        return any(
            _extract_spatial_size(child) is not None or _invalidates_spatial_size(child) for child in step.transforms
        )
    if isinstance(step, albumentations.OneOf):
        branch_sizes = [_extract_spatial_size(branch) for branch in step.transforms]
        if any(size is not None for size in branch_sizes):
            return step.p != 1.0 or any(size != branch_sizes[0] for size in branch_sizes)
    return any(_invalidates_spatial_size(child) for child in step.transforms)


def _invalidates_spatial_size(step: Any) -> bool:
    if isinstance(step, albumentations.Compose) and step.p != 1.0:
        return True
    if isinstance(step, (albumentations.OneOf, albumentations.Sequential)):
        return _invalidates_container_size(step)
    if isinstance(step, (albumentations.HorizontalFlip, albumentations.VerticalFlip)):
        return False
    return isinstance(step, albumentations.DualTransform) and _extract_spatial_size(step) is None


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
        elif _invalidates_spatial_size(step):
            image_size = None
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

    def __init__(self, steps: Sequence[Any], *, seed: int | None = None) -> None:
        self.steps = list(steps)
        self.seed = seed

        compose_kwargs: dict[str, Any] = {"telemetry": False}
        if seed is not None:
            compose_kwargs["seed"] = seed

        self._compose = albumentations.Compose(self.steps, **compose_kwargs)
        self._preprocess = extract_preprocess_info(self.steps)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {"image": sample["image"]}
        if sample.get("masks"):
            return self._call_canonical_masks(sample, payload)

        transformed = self._compose(**payload)
        result = dict(sample)
        result["image"] = transformed["image"]
        return result

    def _call_canonical_masks(self, sample: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        masks = list(sample["masks"])
        if len(masks) == 1:
            payload["mask"] = masks[0]
            transformed = self._compose(**payload)
            result = dict(sample)
            result["image"] = transformed["image"]
            result["masks"] = [transformed["mask"]]
            return result

        payload["masks"] = np.stack(masks, axis=0)
        transformed = self._compose(**payload)
        result = dict(sample)
        result["image"] = transformed["image"]
        result["masks"] = [transformed["masks"][idx] for idx in range(len(masks))]
        return result

    def preprocess_info(self) -> PreprocessInfo | None:
        """Return preprocessing metadata derived declaratively from the pipeline steps."""
        return self._preprocess
