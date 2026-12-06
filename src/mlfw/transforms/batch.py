"""Batch-level image and target mixing transforms (MixUp, CutMix, and random composition)."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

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
    Modality,
    TargetInfo,
)
from mlfw.transforms.registry import transform_registry

_PAIR_SHIFT = 1


def _validate_alpha(alpha: float, *, context: str) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ConfigError(f"{context}: 'alpha' must be a finite positive number, got {alpha!r}.")
    return float(alpha)


def _validate_probability(p: float, *, context: str) -> float:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ConfigError(f"{context}: 'p' must be in [0, 1], got {p!r}.")
    return float(p)


def _normalize_inputs(inputs: str | Sequence[str] | None, *, context: str) -> tuple[str, ...] | None:
    if inputs is None:
        return None
    if isinstance(inputs, str):
        if not inputs.strip():
            raise ConfigError(f"{context}: 'inputs' name cannot be empty.")
        return (inputs,)
    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        keys = tuple(inputs)
        if not keys:
            raise ConfigError(f"{context}: 'inputs' cannot be empty.")
        for key in keys:
            if not isinstance(key, str) or not key.strip():
                raise ConfigError(f"{context}: 'inputs' must contain non-empty strings, got {key!r}.")
        if len(set(keys)) != len(keys):
            raise ConfigError(f"{context}: duplicate names in 'inputs': {list(keys)}.")
        return keys
    raise ConfigError(f"{context}: expected string or sequence for 'inputs', got {type(inputs).__name__}.")


def _mix_global_target(target: Tensor, info: TargetInfo, lam: float, *, dtype: torch.dtype) -> Tensor:
    if target.is_floating_point():
        return torch.lerp(target.roll(_PAIR_SHIFT, 0), target, lam)
    if info.num_classes is None:
        raise ConfigError(f"Batch mix on integer target '{info.name}' requires TargetInfo.num_classes.")
    if info.ignore_index is None:
        encoded = one_hot(target.long(), info.num_classes).to(dtype=dtype)
        return torch.lerp(encoded.roll(_PAIR_SHIFT, 0), encoded, lam)

    # Zero-sync GPU masking: any mixed pair touching ignore_index gets an all-zero soft target
    # so CrossEntropyLoss and FocalLoss emit zero loss and zero gradient for that sample.
    valid = target != info.ignore_index
    safe = torch.where(valid, target.long(), 0)
    encoded = one_hot(safe, info.num_classes).to(dtype=dtype)
    pair_valid = valid & valid.roll(_PAIR_SHIFT, 0)
    return torch.lerp(encoded.roll(_PAIR_SHIFT, 0), encoded, lam) * pair_valid.unsqueeze(1)


class _BatchMix(BatchTransformPipeline):
    """Shared pairing, target validation, and probability control for batch mixing transforms."""

    _supports_masks: ClassVar[bool] = False

    def __init__(
        self,
        alpha: float = 1.0,
        p: float = 1.0,
        inputs: str | Sequence[str] | None = None,
        *,
        _targets: Mapping[str, TargetInfo] | None = None,
    ) -> None:
        context = type(self).__name__
        self.alpha = _validate_alpha(alpha, context=context)
        self.p = _validate_probability(p, context=context)
        self.inputs = _normalize_inputs(inputs, context=context)
        self._targets = dict(_targets) if _targets is not None else None
        self._beta = Beta(torch.tensor(self.alpha), torch.tensor(self.alpha))

    def resolve_targets(self, dataset_info: DatasetInfo) -> Self:
        """Bind this batch transform to image inputs and validate target compatibility.

        Args:
            dataset_info (DatasetInfo): Dataset metadata produced before model/task assembly.

        Returns:
            Self: New resolved batch transform ready to apply to collated batches.
        """
        context = type(self).__name__
        image_inputs = tuple(name for name, info in dataset_info.inputs.items() if info.modality is Modality.IMAGE)
        if self.inputs is None:
            if not image_inputs:
                raise ConfigError(f"{context} requires at least one image input in dataset_info.inputs.")
            resolved_inputs = image_inputs
        else:
            unknown = [key for key in self.inputs if key not in image_inputs]
            if unknown:
                raise ConfigError(
                    f"{context} references unknown or non-image input(s) {unknown}; "
                    f"available image inputs: {list(image_inputs)}.",
                )
            resolved_inputs = self.inputs

        open_set = [name for name, info in dataset_info.targets.items() if info.open_set]
        if open_set:
            raise ConfigError(f"{context} cannot mix open-set identity target(s) {open_set}.")

        dense = [name for name, info in dataset_info.targets.items() if info.geometry is Geometry.MASK]
        if dense:
            if not self._supports_masks:
                raise ConfigError(f"{context} cannot mix segmentation mask target(s) {dense}; use CutMix instead.")
            if set(resolved_inputs) != set(image_inputs):
                raise ConfigError(
                    f"{context} cannot mix image input subset {list(resolved_inputs)} while dataset has "
                    f"segmentation mask target(s) {dense}; mix all image inputs {list(image_inputs)} or omit 'inputs'.",
                )

        return type(self)(
            alpha=self.alpha,
            p=self.p,
            inputs=resolved_inputs,
            _targets=dict(dataset_info.targets),
        )

    def __call__(self, batch: Batch) -> Batch:
        """Apply the batch mix with probability ``p`` to batches of size >= 2.

        Args:
            batch (Batch): Collated batch whose image inputs and targets are mixed in lockstep.

        Returns:
            Batch: New batch with mixed images and targets, or ``batch`` unchanged if skipped.
        """
        if self._targets is None or self.inputs is None:
            raise ConfigError(f"{type(self).__name__} must be resolved via resolve_targets(dataset_info) first.")
        if len(batch) < 2:
            return batch
        if self.p < 1.0 and float(torch.rand(())) >= self.p:
            return batch
        return self._apply(batch, self.inputs, self._targets)

    def _draw_lambda(self) -> float:
        return float(self._beta.sample())

    def _require_image_tensors(
        self,
        batch: Batch,
        input_names: tuple[str, ...],
        *,
        require_float: bool = False,
    ) -> dict[str, Tensor]:
        images: dict[str, Tensor] = {}
        context = type(self).__name__
        for name in input_names:
            if name not in batch.inputs:
                raise DataError(f"{context}: missing input '{name}' in batch inputs {sorted(batch.inputs)}.")
            value = batch.inputs[name]
            if not isinstance(value, Tensor):
                raise DataError(f"{context}: input '{name}' must be a Tensor, got {type(value).__name__}.")
            if require_float and not value.is_floating_point():
                raise DataError(
                    f"{context} requires floating-point image tensors (e.g., after Normalize/ToTensorV2), "
                    f"got {value.dtype} for input '{name}'.",
                )
            images[name] = value
        return images

    @abstractmethod
    def _apply(
        self,
        batch: Batch,
        input_names: tuple[str, ...],
        targets: Mapping[str, TargetInfo],
    ) -> Batch: ...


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

    @torch.no_grad()
    def _apply(
        self,
        batch: Batch,
        input_names: tuple[str, ...],
        targets: Mapping[str, TargetInfo],
    ) -> Batch:
        images = self._require_image_tensors(batch, input_names, require_float=True)
        lam = self._draw_lambda()
        target_dtype = next(iter(images.values())).dtype

        mixed_inputs = {name: torch.lerp(img.roll(_PAIR_SHIFT, 0), img, lam) for name, img in images.items()}
        mixed_targets = {
            name: _mix_global_target(batch.targets[name], info, lam, dtype=target_dtype)
            for name, info in targets.items()
            if name in batch.targets
        }
        return Batch(
            inputs={**batch.inputs, **mixed_inputs},
            targets={**batch.targets, **mixed_targets},
            meta=batch.meta,
            size=batch.size,
        )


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

    def _sample_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        half = 0.5 * math.sqrt(1.0 - self._draw_lambda())
        half_h, half_w = int(half * height), int(half * width)
        center_y = int(torch.randint(height, ()))
        center_x = int(torch.randint(width, ()))
        return (
            max(center_y - half_h, 0),
            max(center_x - half_w, 0),
            min(center_y + half_h, height),
            min(center_x + half_w, width),
        )

    @torch.no_grad()
    def _apply(
        self,
        batch: Batch,
        input_names: tuple[str, ...],
        targets: Mapping[str, TargetInfo],
    ) -> Batch:
        images = self._require_image_tensors(batch, input_names)
        first = next(iter(images.values()))
        if first.ndim < 3:
            raise DataError(f"CutMix requires spatial image tensors with ndim >= 3, got shape {tuple(first.shape)}.")
        height, width = int(first.shape[-2]), int(first.shape[-1])
        for name, img in images.items():
            if img.ndim < 3 or tuple(img.shape[-2:]) != (height, width):
                raise DataError(
                    f"CutMix requires matching spatial shape ({height}, {width}) for input '{name}', "
                    f"got {tuple(img.shape)}.",
                )

        top, left, bottom, right = self._sample_box(height, width)
        lam = 1.0 - (bottom - top) * (right - left) / (height * width)
        target_dtype = first.dtype if first.dtype.is_floating_point else torch.float32

        mixed_inputs: dict[str, Any] = {}
        for name, img in images.items():
            patched = img.clone()
            patched[..., top:bottom, left:right] = img.roll(_PAIR_SHIFT, 0)[..., top:bottom, left:right]
            mixed_inputs[name] = patched

        mixed_targets: dict[str, Tensor] = {}
        for name, info in targets.items():
            if name not in batch.targets:
                continue
            target = batch.targets[name]
            if info.geometry is Geometry.MASK:
                if target.ndim < 3 or tuple(target.shape[-2:]) != (height, width):
                    raise DataError(
                        f"CutMix requires mask target '{name}' to match spatial shape ({height}, {width}), "
                        f"got {tuple(target.shape)}.",
                    )
                patched_mask = target.clone()
                patched_mask[..., top:bottom, left:right] = target.roll(_PAIR_SHIFT, 0)[..., top:bottom, left:right]
                mixed_targets[name] = patched_mask
            else:
                mixed_targets[name] = _mix_global_target(target, info, lam, dtype=target_dtype)

        return Batch(
            inputs={**batch.inputs, **mixed_inputs},
            targets={**batch.targets, **mixed_targets},
            meta=batch.meta,
            size=batch.size,
        )


@transform_registry.register("BatchOneOf")
class BatchOneOf(BatchTransformPipeline):
    """Randomly selects and applies one child batch transform per batch.

    Args:
        transforms (Sequence[BatchTransform | BatchTransformPipeline]): Non-empty candidate batch transforms.
        p (float): Overall probability of applying any candidate transform. Defaults to ``1.0``.
        weights (Sequence[float] | None): Optional positive sampling weights matching ``transforms``.
    """

    def __init__(
        self,
        transforms: Sequence[BatchTransform | BatchTransformPipeline],
        p: float = 1.0,
        weights: Sequence[float] | None = None,
    ) -> None:
        if not transforms:
            raise ConfigError("BatchOneOf requires at least one child batch transform.")
        for child in transforms:
            if not isinstance(child, (BatchTransform, BatchTransformPipeline)):
                raise ConfigError(
                    f"BatchOneOf children must implement BatchTransform, got {type(child).__name__}.",
                )
        self.transforms = tuple(transforms)
        self.p = _validate_probability(p, context="BatchOneOf")

        if weights is None:
            raw_weights = [1.0] * len(self.transforms)
        else:
            raw_weights = list(weights)
            if len(raw_weights) != len(self.transforms):
                raise ConfigError(
                    f"BatchOneOf: 'weights' length ({len(raw_weights)}) must match "
                    f"'transforms' length ({len(self.transforms)}).",
                )
            for weight in raw_weights:
                if (
                    isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not math.isfinite(weight)
                    or weight <= 0
                ):
                    raise ConfigError(f"BatchOneOf: weights must be finite positive numbers, got {weight!r}.")
        self.weights = tuple(float(w) for w in raw_weights)
        probs = torch.tensor(self.weights, dtype=torch.float64)
        self._probs = probs / probs.sum()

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
        return self.transforms[index](batch)
