"""Albumentations pipeline over `Sample` supporting single, shared, and per-input image transforms."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch
from albumentations import BaseCompose, BasicTransform, Compose, Normalize, ReplayCompose, Sequential
from albumentations.core.type_definitions import Targets

from mlfw.core import (
    ConfigError,
    DataError,
    FrameworkError,
    ImageTransformPipeline,
    Sample,
    normalize_input_names,
)
from mlfw.transforms.registry import transform_registry

log = logging.getLogger(__name__)


def _uses_user_data(steps: Sequence[BasicTransform | BaseCompose]) -> bool:
    for step in steps:
        if isinstance(step, BaseCompose):
            if _uses_user_data(step.transforms):
                return True
        elif Targets.USER_DATA.value in getattr(step, "targets", ()):
            return True
    return False


def _make_aliases(primary: str, count: int) -> tuple[str, ...]:
    return tuple(primary if idx == 0 else f"__{primary}_{idx}" for idx in range(count))


def _resolve_mask_keys(
    explicit: tuple[str, ...],
    by_image: Mapping[str, Sequence[str]] | None,
    resolved_inputs: Sequence[str],
    *,
    field: str,
) -> tuple[str, ...]:
    mask_map = by_image or {}
    aligned = tuple(dict.fromkeys(mask for key in resolved_inputs for mask in mask_map.get(key, ())))
    if not explicit:
        return aligned
    if invalid := [key for key in explicit if key not in aligned]:
        raise ConfigError(
            f"AlbumentationsPipeline {field} {invalid} are not aligned with selected inputs "
            f"{list(resolved_inputs)}; aligned {field}: {list(aligned)}.",
        )
    if missing := [key for key in aligned if key not in explicit]:
        raise ConfigError(
            f"AlbumentationsPipeline '{field}' must include {missing} for selected inputs {list(resolved_inputs)}. "
            f"Omit '{field}' to include all aligned masks automatically."
        )
    return explicit


def _build_compose(
    steps: Sequence[BasicTransform | BaseCompose],
    input_aliases: Sequence[tuple[str, str]],
    mask_aliases: Sequence[str],
    compose_kwargs: Mapping[str, Any],
) -> Compose:
    options: dict[str, Any] = {"telemetry": False, **compose_kwargs}
    extra_targets = {alias: "image" for _, alias in input_aliases[1:]} | {alias: "mask" for alias in mask_aliases[1:]}
    if extra_targets:
        options["additional_targets"] = extra_targets
    try:
        return Compose(steps, **options)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid albumentations.Compose option: {exc}") from exc


def _stack_views(drawn: Sequence[Any], *, key: str) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for index, item in enumerate(drawn):
        if not isinstance(item, torch.Tensor) or not item.is_floating_point() or item.ndim != 3:
            kind = (
                f"shape {tuple(item.shape)} ({item.dtype})" if isinstance(item, torch.Tensor) else type(item).__name__
            )
            raise DataError(
                f"AlbumentationsPipeline: view {index} of input '{key}' must be a floating-point [C, H, W] tensor, "
                f"got {kind}.",
            )
        if tensors and (item.shape != tensors[0].shape or item.dtype != tensors[0].dtype):
            raise DataError(
                f"AlbumentationsPipeline: view {index} of input '{key}' has shape {tuple(item.shape)} ({item.dtype}), "
                f"expected {tuple(tensors[0].shape)} ({tensors[0].dtype}).",
            )
        tensors.append(item)
    return torch.stack(tensors, dim=0)


@transform_registry.register("albumentations")
class AlbumentationsPipeline(ImageTransformPipeline):
    """Sample pipeline that applies Albumentations steps to images and their aligned masks.

    When resolving targets, omitted or empty ``masks`` and ``aux_masks`` select all aligned masks.
    Each nonempty list must cover all masks of its kind for the selected inputs.

    Args:
        steps (Sequence[BasicTransform | BaseCompose]): Ordered transforms and containers such as ``OneOf``.
        inputs (str | Sequence[str] | None): Image input name(s) transformed synchronously; ``None``
            resolves to all declared ``Geometry.IMAGE`` inputs when ``resolve_targets()`` runs.
        masks (str | Sequence[str]): Mask target name(s) in ``sample.targets`` transformed alongside ``inputs``.
        aux_masks (str | Sequence[str]): Auxiliary mask name(s) in ``sample.aux`` transformed alongside ``inputs``.
        views (int): Number of repeated draws from one selected image stacked along axis 0 (``[V, C, H, W]``).
            Draws reuse the same input image, so transforms must leave it unchanged. Defaults to ``1``.
        independent (bool): Whether each selected image input receives an independent transform draw instead of
            shared parameters. Defaults to ``False``.
        **compose_kwargs (Any): Extra options forwarded to ``albumentations.Compose`` (e.g. ``p``,
            ``seed``, ``is_check_shapes``). ``additional_targets`` is managed internally and refused.
    """

    def __init__(
        self,
        steps: Sequence[BasicTransform | BaseCompose],
        *,
        inputs: str | Sequence[str] | None = None,
        masks: str | Sequence[str] = (),
        aux_masks: str | Sequence[str] = (),
        views: int = 1,
        independent: bool = False,
        **compose_kwargs: Any,
    ) -> None:
        if "additional_targets" in compose_kwargs:
            raise ConfigError(
                "AlbumentationsPipeline: 'additional_targets' is derived from 'inputs', 'masks', and 'aux_masks' "
                "and cannot be set manually.",
            )
        if type(views) is not int or views < 1:
            raise ConfigError(f"AlbumentationsPipeline: 'views' must be a positive integer, got {views!r}.")
        if type(independent) is not bool:
            raise ConfigError(f"AlbumentationsPipeline: 'independent' must be a bool, got {independent!r}.")
        if views > 1 and independent:
            raise ConfigError("AlbumentationsPipeline: 'views' > 1 and 'independent=True' cannot be combined.")
        self.views = views
        self.independent = independent

        self.steps = list(steps)
        self.inputs = (
            normalize_input_names(inputs, field="AlbumentationsPipeline.inputs") if inputs is not None else None
        )
        self.masks = normalize_input_names(masks, field="AlbumentationsPipeline.masks", allow_empty=True)
        self.aux_masks = normalize_input_names(aux_masks, field="AlbumentationsPipeline.aux_masks", allow_empty=True)
        self.compose_kwargs = dict(compose_kwargs)
        self._uses_user_data = _uses_user_data(self.steps)

        if self.views > 1 and self.inputs is not None and len(self.inputs) != 1:
            raise ConfigError(
                f"AlbumentationsPipeline: 'views' > 1 requires exactly one selected image input, "
                f"got {list(self.inputs)}.",
            )
        if self.views > 1 or self.independent:
            mode = f"views={self.views}" if self.views > 1 else "independent=True"
            if self.masks or self.aux_masks:
                raise ConfigError(
                    f"AlbumentationsPipeline: {mode} cannot be combined with aligned masks or auxiliary masks.",
                )
            if self._uses_user_data:
                raise ConfigError(
                    f"AlbumentationsPipeline: {mode} cannot be combined with transforms using USER_DATA.",
                )

        active_inputs = self.inputs or ("image",)
        self._input_aliases: tuple[tuple[str, str], ...] = tuple(
            zip(active_inputs, _make_aliases("image", len(active_inputs)), strict=True),
        )
        self._mask_aliases: tuple[str, ...] = _make_aliases("mask", len(self.masks) + len(self.aux_masks))
        self._input_keys: frozenset[str] = frozenset(active_inputs)
        self._mask_keys: frozenset[str] = frozenset(self.masks)
        self._aux_mask_keys: frozenset[str] = frozenset(self.aux_masks)

        compose_inputs = self._input_aliases[:1] if self.independent else self._input_aliases
        self._compose = _build_compose(self.steps, compose_inputs, self._mask_aliases, self.compose_kwargs)

    def resolve_targets(
        self,
        image_inputs: Sequence[str],
        masks_by_image: Mapping[str, Sequence[str]] | None = None,
        aux_masks_by_image: Mapping[str, Sequence[str]] | None = None,
    ) -> AlbumentationsPipeline:
        """Resolve this pipeline's image inputs and aligned mask/aux targets against dataset geometry.

        Args:
            image_inputs (Sequence[str]): Available ``Geometry.IMAGE`` input names in the dataset.
            masks_by_image (Mapping[str, Sequence[str]] | None): Optional map from image input name
                to aligned mask target names.
            aux_masks_by_image (Mapping[str, Sequence[str]] | None): Optional map from image input
                name to aligned auxiliary mask names in ``sample.aux``.

        Returns:
            AlbumentationsPipeline: New pipeline instance configured with concrete inputs and masks.
        """
        resolved_inputs = self._resolve_input_keys(tuple(image_inputs))
        pipeline = AlbumentationsPipeline(
            self.steps,
            inputs=resolved_inputs,
            masks=_resolve_mask_keys(self.masks, masks_by_image, resolved_inputs, field="masks"),
            aux_masks=_resolve_mask_keys(self.aux_masks, aux_masks_by_image, resolved_inputs, field="aux_masks"),
            views=self.views,
            independent=self.independent,
            **self.compose_kwargs,
        )
        if self.views > 1:
            log.info(
                "Input '%s' reuses the same image for %d views. Avoid in-place transforms that change later views.",
                resolved_inputs[0],
                self.views,
            )
        return pipeline

    def __call__(self, sample: Sample) -> Sample:
        """Apply the Albumentations pipeline to the bound inputs and any present mask/aux targets.

        Args:
            sample (Sample): Raw decoded sample prior to tensor encoding.

        Returns:
            Sample: New sample with transformed image inputs, masks, and auxiliary values.

        Raises:
            DataError: If any declared image input is missing or repeated views do not yield matching tensors.
        """
        try:
            if self.views > 1 or self.independent:
                return self._apply_separately(sample)
            target_masks, aux_masks = self._match_present_masks(sample)
            payload = self._build_payload(sample, target_masks, aux_masks)
            transformed = self._compose(**payload)
        except FrameworkError:
            raise
        except ValueError as exc:
            keys = [key for key, _ in self._input_aliases]
            raise DataError(f"Albumentations failed for inputs {keys}: {exc}") from exc
        return self._rebuild_sample(sample, transformed, target_masks, aux_masks)

    def _apply_separately(self, sample: Sample) -> Sample:
        next_inputs = dict(sample.inputs)
        for key, _ in self._input_aliases:
            if key not in sample.inputs:
                raise DataError(
                    f"AlbumentationsPipeline: missing input '{key}' in sample inputs {sorted(sample.inputs)}.",
                )
            image = sample.inputs[key]
            if self.views > 1:
                drawn = [self._compose(image=image)["image"] for _ in range(self.views)]
                next_inputs[key] = _stack_views(drawn, key=key)
            else:
                next_inputs[key] = self._compose(image=image)["image"]
        return replace(sample, inputs=next_inputs)

    def _resolve_input_keys(self, available: tuple[str, ...]) -> tuple[str, ...]:
        if self.inputs is None:
            if not available:
                raise ConfigError("AlbumentationsPipeline requires at least one image input in data.inputs.")
            return available
        unknown = [key for key in self.inputs if key not in available]
        if unknown:
            raise ConfigError(
                f"AlbumentationsPipeline references unknown or non-image input(s) {unknown}; "
                f"available image inputs: {list(available)}.",
            )
        return self.inputs

    def _match_present_masks(self, sample: Sample) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        if not self._mask_aliases:
            return [], []
        target_keys = [key for key in self.masks if key in sample.targets]
        aux_keys = [key for key in self.aux_masks if key in sample.aux]
        target_masks = list(zip(target_keys, self._mask_aliases, strict=False))
        aux_masks = list(zip(aux_keys, self._mask_aliases[len(target_masks) :], strict=False))
        return target_masks, aux_masks

    def _build_payload(
        self,
        sample: Sample,
        target_masks: Sequence[tuple[str, str]],
        aux_masks: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, alias in self._input_aliases:
            if key not in sample.inputs:
                raise DataError(
                    f"AlbumentationsPipeline: missing input '{key}' in sample inputs {sorted(sample.inputs)}.",
                )
            payload[alias] = sample.inputs[key]
        for key, alias in target_masks:
            payload[alias] = sample.targets[key]
        for key, alias in aux_masks:
            payload[alias] = sample.aux[key]
        if self._uses_user_data:
            payload[Targets.USER_DATA.value] = self._build_user_data(sample)
        return payload

    def _build_user_data(self, sample: Sample) -> Sample:
        return Sample(
            inputs={k: v for k, v in sample.inputs.items() if k not in self._input_keys},
            targets={k: v for k, v in sample.targets.items() if k not in self._mask_keys},
            meta=dict(sample.meta),
            aux={k: v for k, v in sample.aux.items() if k not in self._aux_mask_keys},
        )

    def _rebuild_sample(
        self,
        sample: Sample,
        transformed: Mapping[str, Any],
        target_masks: Sequence[tuple[str, str]],
        aux_masks: Sequence[tuple[str, str]],
    ) -> Sample:
        base: Sample = transformed[Targets.USER_DATA.value] if self._uses_user_data else sample
        inputs = dict(base.inputs)
        targets = dict(base.targets) if target_masks or self._uses_user_data else base.targets
        aux = dict(base.aux) if aux_masks or self._uses_user_data else base.aux

        for key, alias in self._input_aliases:
            inputs[key] = transformed[alias]
        for key, alias in target_masks:
            targets[key] = transformed[alias]
        for key, alias in aux_masks:
            aux[key] = transformed[alias]
        return Sample(inputs=inputs, targets=targets, meta=base.meta, aux=aux)


_UNCONDITIONAL_COMPOSES = (Compose, Sequential, ReplayCompose)


def _collect_normalizations(
    steps: Sequence[BasicTransform | BaseCompose],
    *,
    unconditional: bool,
) -> list[tuple[Normalize, bool]]:
    found: list[tuple[Normalize, bool]] = []
    for step in steps:
        if isinstance(step, BaseCompose):
            child_unconditional = (
                unconditional and type(step) in _UNCONDITIONAL_COMPOSES and float(getattr(step, "p", 1.0)) >= 1.0
            )
            found.extend(_collect_normalizations(step.transforms, unconditional=child_unconditional))
        elif isinstance(step, Normalize):
            step_unconditional = unconditional and float(getattr(step, "p", 1.0)) >= 1.0
            found.append((step, step_unconditional))
    return found


def extract_normalization(transforms: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Extract per-input standard ``A.Normalize`` stats from resolved evaluation transforms."""
    found_by_input: dict[str, list[tuple[Normalize, bool]]] = {}
    for transform in transforms:
        if not isinstance(transform, AlbumentationsPipeline) or transform.inputs is None:
            continue
        found = _collect_normalizations(transform.steps, unconditional=float(transform._compose.p) >= 1.0)
        if not found:
            continue
        for input_name in transform.inputs:
            found_by_input.setdefault(input_name, []).extend(found)

    result: dict[str, dict[str, Any]] = {}
    for input_name, entries in found_by_input.items():
        if len(entries) > 1:
            log.warning(
                "Input '%s' has multiple normalization transforms; omitting normalization from manifest.",
                input_name,
            )
            continue
        step, is_unconditional = entries[0]
        if (
            not is_unconditional
            or getattr(step, "normalization", "standard") != "standard"
            or step.mean is None
            or step.std is None
            or step.max_pixel_value is None
        ):
            continue
        mean = [float(step.mean)] if isinstance(step.mean, (int, float)) else [float(v) for v in step.mean]
        std = [float(step.std)] if isinstance(step.std, (int, float)) else [float(v) for v in step.std]
        result[input_name] = {"mean": mean, "std": std, "max_pixel_value": float(step.max_pixel_value)}
    return result
