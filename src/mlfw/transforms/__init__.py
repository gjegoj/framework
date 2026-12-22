"""Sample and batch image transforms, custom augmentations, and Albumentations-backed registry."""

from torch import Tensor

from mlfw.core import DataError, Sample
from mlfw.transforms.albumentations import AlbumentationsPipeline, extract_normalization
from mlfw.transforms.augmentations import Rotate90WithTarget
from mlfw.transforms.batch import BatchOneOf, CutMix, MixUp, Mosaic
from mlfw.transforms.registry import is_sample_only_transform, transform_registry

__all__ = [
    "AlbumentationsPipeline",
    "BatchOneOf",
    "CutMix",
    "MixUp",
    "Mosaic",
    "Rotate90WithTarget",
    "extract_normalization",
    "is_sample_only_transform",
    "transform_registry",
    "validate_named_images",
]


def validate_named_images(sample: Sample) -> Sample:
    """Catch missing CHW conversion before collation turns HWC arrays into tensors."""
    for key, image in sample.inputs.items():
        if not isinstance(image, Tensor) or image.ndim != 3 or not image.is_floating_point():
            raise DataError(
                f"Input '{key}' requires a floating-point [C, H, W] tensor. Check normalization and ToTensorV2."
            )
    return sample
