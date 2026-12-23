"""Batch-level image and target mixing transforms (MixUp, CutMix, Mosaic, and random composition)."""

from __future__ import annotations

import copy
import math
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Self, TypeGuard

import torch
from torch import Tensor
from torch.distributions import Beta
from torch.nn.functional import one_hot

from mlfw.core import (
    Batch,
    BatchTransform,
    BatchTransformPipeline,
    ConfigError,
    DataError,
    DatasetInfo,
    Geometry,
    ImageTransformPipeline,
    Modality,
    TargetInfo,
    normalize_input_names,
)
from mlfw.transforms.registry import is_sample_only_transform, transform_registry


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_positive_float(value: float, *, name: str, context: str) -> float:
    if not _is_finite_number(value) or value <= 0:
        raise ConfigError(f"{context}: '{name}' must be a finite positive number, got {value!r}.")
    return float(value)


def _validate_probability(probability: float, *, context: str) -> float:
    if not _is_finite_number(probability) or not 0.0 <= probability <= 1.0:
        raise ConfigError(f"{context}: 'p' must be in [0, 1], got {probability!r}.")
    return float(probability)


def _blend_rolled(tensor: Tensor, weights: Sequence[float]) -> Tensor:
    # Pairwise mixes pass normalized (weight, 1 - weight), where lerp avoids an extra allocation.
    if len(weights) == 2:
        return torch.lerp(tensor.roll(1, 0), tensor, weights[0])
    result = tensor * weights[0]
    for shift, weight in enumerate(weights[1:], start=1):
        result.add_(tensor.roll(shift, 0), alpha=weight)
    return result


def _mix_global_target(target: Tensor, info: TargetInfo, weights: Sequence[float], *, dtype: torch.dtype) -> Tensor:
    if target.is_floating_point():
        return _blend_rolled(target, weights)
    if info.num_classes is None:
        raise ConfigError(f"Batch mix on integer target '{info.name}' requires TargetInfo.num_classes.")
    if info.ignore_index is None:
        encoded = one_hot(target.long(), info.num_classes).to(dtype=dtype)
        return _blend_rolled(encoded, weights)

    # Zero-sync GPU masking: any mixed group whose contributing sources (weight > 0) touch ignore_index
    # gets an all-zero soft target so CrossEntropyLoss and FocalLoss emit zero loss and gradient.
    valid = target != info.ignore_index
    safe_target = torch.where(valid, target.long(), 0)
    encoded = one_hot(safe_target, info.num_classes).to(dtype=dtype)
    valid_groups = torch.ones_like(valid)
    for shift, weight in enumerate(weights):
        if weight > 0.0:
            valid_groups &= valid if shift == 0 else valid.roll(shift, 0)
    return _blend_rolled(encoded, weights) * valid_groups.unsqueeze(1)


def _require_spatial_shape(images: Mapping[str, Tensor], *, context: str, min_size: int = 1) -> tuple[int, int]:
    reference_image = next(iter(images.values()))
    if reference_image.ndim < 3:
        raise DataError(
            f"{context} requires spatial image tensors with ndim >= 3, got shape {tuple(reference_image.shape)}.",
        )
    height, width = int(reference_image.shape[-2]), int(reference_image.shape[-1])
    if height < min_size or width < min_size:
        raise DataError(f"{context} requires spatial size >= ({min_size}, {min_size}), got ({height}, {width}).")
    for name, image in images.items():
        if image.ndim < 3 or tuple(image.shape[-2:]) != (height, width):
            raise DataError(
                f"{context} requires matching spatial shape ({height}, {width}) for input '{name}', "
                f"got {tuple(image.shape)}.",
            )
    return height, width


@dataclass(frozen=True, slots=True)
class _MixPlan:
    """Sampled batch-mixing operation shared across images, masks, and global targets.

    Attributes:
        weights (tuple[float, ...]): Area/blend contributions where ``weights[shift]`` corresponds
            to ``tensor.roll(shift, 0)``.
        apply (Callable[[Tensor], Tensor]): Spatial or pixel-wise mix applied to images and masks.
    """

    weights: tuple[float, ...]
    apply: Callable[[Tensor], Tensor]


class _BatchMix(BatchTransformPipeline):
    """Shared pairing, target validation, and probability control for batch mixing transforms."""

    mixes_targets: ClassVar[bool] = True
    _supports_masks: ClassVar[bool] = False
    _require_float_images: ClassVar[bool] = False

    def __init__(self, p: float = 1.0, inputs: str | Sequence[str] | None = None) -> None:
        self._context = type(self).__name__
        self.p = _validate_probability(p, context=self._context)
        self.inputs = normalize_input_names(inputs, field=f"{self._context}.inputs") if inputs is not None else None
        self._targets: dict[str, TargetInfo] | None = None

    def resolve_targets(self, dataset_info: DatasetInfo) -> Self:
        """Bind this batch transform to image inputs and validate target compatibility.

        Args:
            dataset_info (DatasetInfo): Dataset metadata produced before model/task assembly.

        Returns:
            Self: New resolved batch transform ready to apply to collated batches.
        """
        image_inputs = tuple(name for name, info in dataset_info.inputs.items() if info.modality is Modality.IMAGE)
        if self.inputs is None:
            if not image_inputs:
                raise ConfigError(f"{self._context} requires at least one image input in dataset_info.inputs.")
            resolved_inputs = image_inputs
        else:
            unknown = [key for key in self.inputs if key not in image_inputs]
            if unknown:
                raise ConfigError(
                    f"{self._context} references unknown or non-image input(s) {unknown}; "
                    f"available image inputs: {list(image_inputs)}.",
                )
            resolved_inputs = self.inputs

        active_targets = {name: info for name, info in dataset_info.targets.items() if info.has_target}
        self._validate_targets(active_targets, resolved_inputs=resolved_inputs, image_inputs=image_inputs)

        resolved = copy.copy(self)
        resolved.inputs = resolved_inputs
        resolved._targets = active_targets
        return resolved

    def _validate_targets(
        self,
        targets: Mapping[str, TargetInfo],
        *,
        resolved_inputs: tuple[str, ...],
        image_inputs: tuple[str, ...],
    ) -> None:
        open_set = [name for name, info in targets.items() if info.open_set]
        if open_set:
            raise ConfigError(f"{self._context} cannot mix open-set identity target(s) {open_set}.")

        mask_names = [name for name, info in targets.items() if info.geometry is Geometry.MASK]
        if not mask_names:
            return
        if not self._supports_masks:
            raise ConfigError(
                f"{self._context} cannot mix segmentation mask target(s) {mask_names}; use CutMix or Mosaic instead.",
            )
        if set(resolved_inputs) != set(image_inputs):
            raise ConfigError(
                f"{self._context} cannot mix image input subset {list(resolved_inputs)} while dataset has "
                f"segmentation mask target(s) {mask_names}; "
                f"mix all image inputs {list(image_inputs)} or omit 'inputs'.",
            )

    @torch.no_grad()
    def __call__(self, batch: Batch) -> Batch:
        """Apply the batch mix with probability ``p`` to batches of size >= 2.

        Args:
            batch (Batch): Collated batch whose image inputs and targets are mixed in lockstep.

        Returns:
            Batch: New batch with mixed images and targets, or ``batch`` unchanged if skipped.
        """
        if self._targets is None or self.inputs is None:
            raise ConfigError(f"{self._context} must be resolved via resolve_targets(dataset_info) first.")
        if len(batch) < 2 or (self.p < 1.0 and float(torch.rand(())) >= self.p):
            return batch

        images = self._get_images(batch, self.inputs)
        plan = self._sample_plan(images)
        mixed_inputs = {name: plan.apply(image) for name, image in images.items()}
        mixed_targets = self._mix_targets(batch, images, self._targets, plan)
        return Batch(
            inputs={**batch.inputs, **mixed_inputs},
            size=batch.size,
            targets={**batch.targets, **mixed_targets},
            meta=batch.meta,
        )

    def _get_images(self, batch: Batch, input_names: tuple[str, ...]) -> dict[str, Tensor]:
        images: dict[str, Tensor] = {}
        for name in input_names:
            if name not in batch.inputs:
                raise DataError(f"{self._context}: missing input '{name}' in batch inputs {sorted(batch.inputs)}.")
            value = batch.inputs[name]
            if not isinstance(value, Tensor):
                raise DataError(f"{self._context}: input '{name}' must be a Tensor, got {type(value).__name__}.")
            if self._require_float_images and not value.is_floating_point():
                raise DataError(
                    f"{self._context} requires floating-point image tensors (e.g., after Normalize/ToTensorV2), "
                    f"got {value.dtype} for input '{name}'.",
                )
            images[name] = value
        return images

    def _mix_targets(
        self,
        batch: Batch,
        images: Mapping[str, Tensor],
        targets: Mapping[str, TargetInfo],
        plan: _MixPlan,
    ) -> dict[str, Tensor]:
        reference_image = next(iter(images.values()))
        target_dtype = reference_image.dtype if reference_image.dtype.is_floating_point else torch.float32
        mixed_targets: dict[str, Tensor] = {}
        for name, info in targets.items():
            if name not in batch.targets:
                continue
            target = batch.targets[name]
            if info.geometry is Geometry.MASK:
                spatial_shape = (int(reference_image.shape[-2]), int(reference_image.shape[-1]))
                if target.ndim < 3 or tuple(target.shape[-2:]) != spatial_shape:
                    raise DataError(
                        f"{self._context} requires mask target '{name}' to match spatial shape {spatial_shape}, "
                        f"got {tuple(target.shape)}.",
                    )
                mixed_targets[name] = plan.apply(target)
            else:
                mixed_targets[name] = _mix_global_target(target, info, plan.weights, dtype=target_dtype)
        return mixed_targets

    @abstractmethod
    def _sample_plan(self, images: Mapping[str, Tensor]) -> _MixPlan:
        """Sample a per-batch mixing plan shared across images, masks, and global targets."""


@transform_registry.register("MixUp")
class MixUp(_BatchMix):
    """Blend each sample with its shifted batch neighbor using one ``Beta(alpha, alpha)`` weight.

    Args:
        alpha (float): Positive concentration parameter for ``Beta(alpha, alpha)``. Defaults to ``1.0``.
        p (float): Probability of applying the transform to a batch. Defaults to ``1.0``.
        inputs (str | Sequence[str] | None): Image input name(s) to blend; ``None`` resolves to all
            ``Modality.IMAGE`` inputs in ``DatasetInfo``.
    """

    _supports_masks = False
    _require_float_images = True

    def __init__(self, alpha: float = 1.0, p: float = 1.0, inputs: str | Sequence[str] | None = None) -> None:
        super().__init__(p=p, inputs=inputs)
        self.alpha = _validate_positive_float(alpha, name="alpha", context=self._context)
        self._beta = Beta(torch.tensor(self.alpha), torch.tensor(self.alpha))

    def _sample_plan(self, images: Mapping[str, Tensor]) -> _MixPlan:
        weight = float(self._beta.sample())
        weights = (weight, 1.0 - weight)
        return _MixPlan(weights=weights, apply=lambda tensor: _blend_rolled(tensor, weights))


@transform_registry.register("CutMix")
class CutMix(_BatchMix):
    """Paste a random patch from each sample's neighbor into images and aligned segmentation masks.

    Global targets (classification, multilabel, regression) are mixed by the exact surviving area
    fraction after edge clipping, while ``Geometry.MASK`` targets receive the same pasted patch.

    Args:
        alpha (float): Positive concentration parameter for ``Beta(alpha, alpha)``. Defaults to ``1.0``.
        p (float): Probability of applying the transform to a batch. Defaults to ``1.0``.
        inputs (str | Sequence[str] | None): Image input name(s) to patch; ``None`` resolves to all
            ``Modality.IMAGE`` inputs in ``DatasetInfo``.
    """

    _supports_masks = True

    def __init__(self, alpha: float = 1.0, p: float = 1.0, inputs: str | Sequence[str] | None = None) -> None:
        super().__init__(p=p, inputs=inputs)
        self.alpha = _validate_positive_float(alpha, name="alpha", context=self._context)
        self._beta = Beta(torch.tensor(self.alpha), torch.tensor(self.alpha))

    def _sample_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        half_ratio = 0.5 * math.sqrt(1.0 - float(self._beta.sample()))
        half_height, half_width = int(half_ratio * height), int(half_ratio * width)
        center_y = int(torch.randint(height, ()))
        center_x = int(torch.randint(width, ()))
        return (
            max(center_y - half_height, 0),
            max(center_x - half_width, 0),
            min(center_y + half_height, height),
            min(center_x + half_width, width),
        )

    def _sample_plan(self, images: Mapping[str, Tensor]) -> _MixPlan:
        height, width = _require_spatial_shape(images, context=self._context)
        top, left, bottom, right = self._sample_box(height, width)
        patch_weight = (bottom - top) * (right - left) / (height * width)

        def apply(tensor: Tensor) -> Tensor:
            # Slice the patch before rolling so temporary copies stay patch-sized, not full-batch.
            result = tensor.clone()
            result[..., top:bottom, left:right] = tensor[..., top:bottom, left:right].roll(1, 0)
            return result

        return _MixPlan(weights=(1.0 - patch_weight, patch_weight), apply=apply)


@transform_registry.register("Mosaic")
class Mosaic(_BatchMix):
    """Stitch four rolled batch samples into a 2x2 grid for images and aligned segmentation masks.

    Quadrants are filled in roll order (top-left: 0, top-right: 1, bottom-left: 2, bottom-right: 3)
    without resizing so each pixel keeps its exact source value. Global targets are mixed by the four
    quadrant area fractions, while ``Geometry.MASK`` targets receive the same 2x2 stitch.

    Args:
        split_range (Sequence[float]): Inclusive ``(low, high)`` split fraction range with
            ``0 < low <= high < 1``, sampled independently for height and width once per batch.
            Defaults to ``(0.3, 0.7)``.
        p (float): Probability of applying the transform to a batch. Defaults to ``1.0``.
        inputs (str | Sequence[str] | None): Image input name(s) to stitch; ``None`` resolves to all
            ``Modality.IMAGE`` inputs in ``DatasetInfo``.
    """

    _supports_masks = True

    def __init__(
        self,
        split_range: Sequence[float] = (0.3, 0.7),
        p: float = 1.0,
        inputs: str | Sequence[str] | None = None,
    ) -> None:
        super().__init__(p=p, inputs=inputs)
        if (
            not isinstance(split_range, Sequence)
            or isinstance(split_range, (str, bytes, bytearray))
            or len(split_range) != 2
        ):
            raise ConfigError(f"{self._context}: 'split_range' must be a (low, high) pair, got {split_range!r}.")
        low, high = split_range
        if not (_is_finite_number(low) and _is_finite_number(high)) or not 0.0 < low <= high < 1.0:
            raise ConfigError(
                f"{self._context}: 'split_range' must satisfy 0 < low <= high < 1, got {split_range!r}.",
            )
        self.split_range = (float(low), float(high))

    def _sample_split(self, size: int) -> int:
        low, high = self.split_range
        min_split = max(1, int(size * low))
        max_split = min(size - 1, max(min_split, int(size * high)))
        return int(torch.randint(min_split, max_split + 1, ()))

    def _sample_plan(self, images: Mapping[str, Tensor]) -> _MixPlan:
        height, width = _require_spatial_shape(images, context=self._context, min_size=2)
        split_y = self._sample_split(height)
        split_x = self._sample_split(width)
        area = float(height * width)
        weights = (
            (split_y * split_x) / area,
            (split_y * (width - split_x)) / area,
            ((height - split_y) * split_x) / area,
            ((height - split_y) * (width - split_x)) / area,
        )

        def apply(tensor: Tensor) -> Tensor:
            # Slice each quadrant before rolling so temporary copies are quadrant-sized, not full-batch.
            result = tensor.clone()
            result[..., :split_y, split_x:] = tensor[..., :split_y, split_x:].roll(1, 0)
            result[..., split_y:, :split_x] = tensor[..., split_y:, :split_x].roll(2, 0)
            result[..., split_y:, split_x:] = tensor[..., split_y:, split_x:].roll(3, 0)
            return result

        return _MixPlan(weights=weights, apply=apply)


@transform_registry.register("BatchOneOf")
class BatchOneOf(BatchTransformPipeline):
    """Randomly selects and applies one child batch transform per batch.

    Args:
        transforms (Sequence[BatchTransform]): Non-empty candidate batch transforms.
        p (float): Overall probability of applying any candidate transform. Defaults to ``1.0``.
        weights (Sequence[float] | None): Optional positive sampling weights matching ``transforms``.
    """

    def __init__(
        self,
        transforms: Sequence[BatchTransform],
        p: float = 1.0,
        weights: Sequence[float] | None = None,
    ) -> None:
        if not transforms:
            raise ConfigError("BatchOneOf requires at least one child batch transform.")
        for index, child in enumerate(transforms):
            if isinstance(child, ImageTransformPipeline) or is_sample_only_transform(child):
                raise ConfigError(
                    f"BatchOneOf.transforms[{index}] must be a batch transform, "
                    f"got sample transform {type(child).__name__}.",
                )
            if not callable(child):
                raise ConfigError(
                    f"BatchOneOf.transforms[{index}] must be callable, got {type(child).__name__}.",
                )
        self.transforms = tuple(transforms)
        self.p = _validate_probability(p, context="BatchOneOf")

        if weights is None:
            self.weights = (1.0,) * len(self.transforms)
        else:
            raw_weights = list(weights)
            if len(raw_weights) != len(self.transforms):
                raise ConfigError(
                    f"BatchOneOf: 'weights' length ({len(raw_weights)}) must match "
                    f"'transforms' length ({len(self.transforms)}).",
                )
            self.weights = tuple(
                _validate_positive_float(weight, name="weights", context="BatchOneOf") for weight in raw_weights
            )
        probs = torch.tensor(self.weights, dtype=torch.float64)
        self._probs = probs / probs.sum()

    @property
    def mixes_targets(self) -> bool:
        """Whether any candidate child transform produces mixed soft targets."""
        return any(getattr(child, "mixes_targets", False) for child in self.transforms)

    def resolve_targets(self, dataset_info: DatasetInfo) -> BatchOneOf:
        """Resolve every child batch transform against ``dataset_info``."""
        resolved = [
            child.resolve_targets(dataset_info) if isinstance(child, BatchTransformPipeline) else child
            for child in self.transforms
        ]
        return BatchOneOf(resolved, p=self.p, weights=self.weights)

    def __call__(self, batch: Batch) -> Batch:
        """Apply one randomly selected child transform to ``batch``."""
        if self.p < 1.0 and float(torch.rand(())) >= self.p:
            return batch
        index = int(torch.multinomial(self._probs, 1))
        child = self.transforms[index]
        result = child(batch)
        if not isinstance(result, Batch):
            name = getattr(child, "__name__", type(child).__name__)
            raise DataError(f"BatchOneOf child {index} ({name}) must return Batch, got {type(result).__name__}.")
        return result
