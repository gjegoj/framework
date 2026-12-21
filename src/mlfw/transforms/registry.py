"""Transform registry resolving custom augmentations and native `albumentations` classes."""

from __future__ import annotations

from typing import Any

import albumentations

from mlfw.core import CATALOG, Category, Registry

_ABSTRACT_TRANSFORM_BASES = (
    albumentations.BasicTransform,
    albumentations.BaseCompose,
    albumentations.ImageOnlyTransform,
    albumentations.DualTransform,
)


def _is_albumentations_transform(obj: Any) -> bool:
    return (
        isinstance(obj, type)
        and issubclass(obj, (albumentations.BasicTransform, albumentations.BaseCompose))
        and obj not in _ABSTRACT_TRANSFORM_BASES
    )


def is_sample_only_transform(obj: Any) -> bool:
    """Return True when ``obj`` is a sample-level image transform that cannot operate on collated batches."""
    return isinstance(obj, (albumentations.BasicTransform, albumentations.BaseCompose))


transform_registry: Registry[Any] = CATALOG.registry(
    Category.TRANSFORMS,
    fallback_modules=("albumentations",),
    fallback_filter=_is_albumentations_transform,
)
