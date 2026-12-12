"""Model extension point and routing of public features to independent heads."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import torch
from torch import Tensor, nn

from mlfw.core import (
    ConfigError,
    InputInfo,
    Layout,
    Modality,
    ModelError,
    ModelOutput,
    TensorInfo,
    normalize_input_names,
)
from mlfw.models.features import FeatureHooks
from mlfw.models.heads import Head, LinearHead

_RESERVED_MODULE_NAMES: frozenset[str] = frozenset(dir(nn.ModuleDict()))


class FeatureKey(StrEnum):
    """Standard feature dictionary keys exposed by built-in models (aliases may use any custom key)."""

    UNPOOLED = "unpooled"  # pre-pooling backbone output (CNN: [B, C, H, W], ViT: [B, N, C])
    POOLED = "pooled"  # [B, C] backbone vector before shared projection
    EMBEDDING = "embedding"  # [B, C] shared vector after projection (equals pooled if unprojected)
    DECODER = "decoder"  # [B, C, H, W] dense decoder feature map


@dataclass(frozen=True, slots=True)
class _HeadRoute:
    """Routing, optional input channel check, and hooks for one registered head."""

    source: str
    expected_in_features: int | None = None
    hooks: FeatureHooks | None = None


def _validate_module_name(name: str, *, label: str) -> None:
    if not name or "." in name or name in _RESERVED_MODULE_NAMES:
        raise ConfigError(f"Invalid or reserved PyTorch {label} name {name!r}. Rename it.")


class Model(nn.Module, ABC):
    """Base network owning feature extraction, shared projection, intermediate hooks, and task heads.

    Subclasses implement `feature_info` and `extract_features`. Everything else — shared projection
    (`pooled -> embedding`), optional forward hooks, and multi-head routing — is handled here.
    """

    def __init__(self) -> None:
        super().__init__()
        self.heads = nn.ModuleDict()
        self.projection: nn.Module | None = None
        self._projection_out_features: int | None = None
        self._model_hooks: FeatureHooks | None = None
        self._head_routes: dict[str, _HeadRoute] = {}

    @property
    @abstractmethod
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        """Declare native features returned by `extract_features` (`None` if shape is non-standard)."""

    @abstractmethod
    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        """Run the backbone over `inputs` and return native features keyed by name."""

    def resolve_inputs(
        self, available_inputs: Mapping[str, InputInfo], inputs: str | Sequence[str] | None = None
    ) -> None:
        """Validate or select dataset input streams before feature and head assembly."""
        del available_inputs
        if inputs is not None:
            raise ConfigError(f"model.inputs is not supported by {type(self).__name__}.")

    def default_head(self, source: str, prediction: TensorInfo, in_features: int) -> Head:
        """Build the default prediction head when a task does not declare one explicitly."""
        feature = self.available_features.get(source)
        if prediction.layout != Layout.GLOBAL or (feature is not None and feature.layout != Layout.GLOBAL):
            raise ConfigError(f"No default head for source {source!r} and {prediction.layout} prediction.")
        return LinearHead(in_features, prediction.channels)

    def infer_feature_info(self, source: str, tensor: Tensor) -> TensorInfo:
        """Infer shape contract for a probed feature tensor whose layout was not statically declared."""
        if tensor.ndim == 2:
            return TensorInfo(Layout.GLOBAL, tensor.shape[1])
        if tensor.ndim == 4:
            return TensorInfo(Layout.SPATIAL, tensor.shape[1])
        raise ConfigError(
            f"Feature '{source}' has shape {tuple(tensor.shape)}; declare in_features for a custom head.",
        )

    @property
    def available_features(self) -> Mapping[str, TensorInfo | None]:
        """All addressable model features: native outputs, shared embedding, and hooked features."""
        features: dict[str, TensorInfo | None] = dict(self.feature_info)
        if FeatureKey.POOLED in features:
            if self.projection is None:
                features[FeatureKey.EMBEDDING] = features[FeatureKey.POOLED]
            elif self._projection_out_features is not None:
                features[FeatureKey.EMBEDDING] = TensorInfo(Layout.GLOBAL, self._projection_out_features)
            else:
                features[FeatureKey.EMBEDDING] = None
        if self._model_hooks is not None:
            for feature_name in self._model_hooks.paths:
                features[feature_name] = None
        return features

    def configure_features(self, features: Mapping[str, str], projection: nn.Module | None = None) -> None:
        """Register intermediate model hooks (`name -> module.path`) and optional shared projection."""
        if self.heads:
            raise ConfigError("Cannot reconfigure model features after heads have been added.")
        if overlap := (set(self.feature_info) | {FeatureKey.EMBEDDING}) & features.keys():
            raise ConfigError(f"Feature names collide with built-in model features: {sorted(overlap)}.")
        if any(path.split(".")[0] == "heads" for path in features.values()):
            raise ConfigError("Model feature paths cannot reference task heads.")
        out_features = self._validate_projection(projection) if projection is not None else None
        previous_projection, previous_out_features = self.projection, self._projection_out_features
        self.projection = projection
        self._projection_out_features = out_features
        try:
            hooks = FeatureHooks(self, features) if features else None
        except ConfigError:
            self.projection, self._projection_out_features = previous_projection, previous_out_features
            raise
        if self._model_hooks is not None:
            self._model_hooks.remove()
        self._model_hooks = hooks

    def add_head(
        self,
        name: str,
        source: str,
        head: Head,
        *,
        features: Mapping[str, str] | None = None,
        in_features: int | None = None,
    ) -> None:
        """Attach a prediction head reading `source` and optional intermediate head hooks."""
        _validate_module_name(name, label="head")
        if name in self.heads:
            raise ConfigError(f"Duplicate head {name!r}.")
        if source not in self.available_features:
            available = sorted(self.available_features)
            raise ConfigError(f"Head {name!r} references unknown model feature {source!r}. Available: {available}.")
        hooks = FeatureHooks(head, features) if features else None
        self.heads[name] = head
        self._head_routes[name] = _HeadRoute(source=source, expected_in_features=in_features, hooks=hooks)

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Run feature extraction, projection, hooks, and all attached task heads."""
        features = self.forward_features(inputs)
        outputs: dict[str, Tensor] = {}
        head_features: dict[str, dict[str, Tensor]] = {}
        for head_name, head in self.heads.items():
            output, intermediate_features = self._forward_head(head_name, head, features)
            outputs[head_name] = output
            if intermediate_features is not None:
                head_features[head_name] = intermediate_features
        return ModelOutput(
            outputs=outputs,
            features=self._select_output_features(features),
            head_features=head_features,
        )

    def forward_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        """Run feature extraction, shared projection, and model hooks without running heads."""
        if self._model_hooks is None:
            return self._extract_and_project(inputs)
        with self._model_hooks.collect() as intermediate_features:
            features = self._extract_and_project(inputs)
        if overlap := intermediate_features.keys() & features.keys():
            raise ModelError(f"Hooked features collide with extracted features: {sorted(overlap)}.")
        return {**features, **intermediate_features}

    def _validate_projection(self, projection: nn.Module) -> int | None:
        pooled = self.feature_info.get(FeatureKey.POOLED)
        if pooled is None or pooled.layout != Layout.GLOBAL:
            raise ConfigError("A projection requires a global 'pooled' model feature.")
        out_features = getattr(projection, "out_features", None)
        if out_features is not None and (type(out_features) is not int or out_features < 1):
            raise ConfigError("Projection out_features must be a positive integer.")
        if isinstance(projection, Head):
            projection.validate_layout(pooled, TensorInfo(Layout.GLOBAL, out_features or pooled.channels))
        return out_features

    def _extract_and_project(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        features = self.extract_features(inputs)
        if missing := self.feature_info.keys() - features.keys():
            raise ModelError(f"Model omitted declared features {sorted(missing)}.")
        if FeatureKey.POOLED in features:
            pooled = features[FeatureKey.POOLED]
            if not isinstance(pooled, Tensor) or pooled.ndim != 2:
                raise ModelError("Feature 'pooled' must be a [B,C] tensor.")
            embedding = pooled if self.projection is None else self.projection(pooled)
            features = {**features, FeatureKey.EMBEDDING: embedding}
        return features

    def _forward_head(
        self, head_name: str, head: nn.Module, features: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        route = self._head_routes[head_name]
        head_input = features[route.source]
        if (
            route.expected_in_features is not None
            and head_input.ndim in (2, 4)
            and head_input.shape[1] != route.expected_in_features
        ):
            raise ModelError(
                f"Head {head_name!r} source {route.source!r} expected {route.expected_in_features} channels, "
                f"got {head_input.shape[1]}."
            )
        if route.hooks is None:
            return head(head_input), None
        with route.hooks.collect() as intermediate_features:
            output: Tensor = head(head_input)
        return output, intermediate_features

    def _select_output_features(self, features: Mapping[str, Tensor]) -> dict[str, Tensor]:
        selected = {name: features[name] for name in self._model_hooks.paths} if self._model_hooks else {}
        if FeatureKey.EMBEDDING in features:
            selected[FeatureKey.EMBEDDING] = features[FeatureKey.EMBEDDING]
        if self.projection is not None and FeatureKey.POOLED in features:
            selected[FeatureKey.POOLED] = features[FeatureKey.POOLED]
        return selected


def _image_tensor(inputs: Mapping[str, Any], key: str) -> Tensor:
    image = inputs.get(key)
    if not isinstance(image, Tensor):
        raise ModelError(f"Expected a Tensor input named '{key}', got {type(image).__name__}. Inputs: {list(inputs)}.")
    return image


def _stack_images(inputs: Mapping[str, Any], names: tuple[str, ...]) -> Tensor:
    images = [_image_tensor(inputs, key) for key in names]
    first = images[0]
    for key, image in zip(names, images, strict=True):
        if image.ndim != 4 or not image.is_floating_point():
            raise ModelError(
                f"Expected floating-point [B, C, H, W] for '{key}', got shape {tuple(image.shape)} ({image.dtype})."
            )
        if image.shape != first.shape or image.dtype != first.dtype or image.device != first.device:
            raise ModelError(
                f"Input '{key}' ({tuple(image.shape)}, {image.dtype}, {image.device}) does not match "
                f"'{names[0]}' ({tuple(first.shape)}, {first.dtype}, {first.device})."
            )
    # CPU autocast cannot promote FP16 inputs under BF16. Stacking must preserve their dtype.
    with torch.autocast(device_type=first.device.type, enabled=False):
        return torch.stack(images, dim=1)


class ImageModel(Model):
    """Run one image encoder over individual images, stacked views or ordered image inputs."""

    inputs: tuple[str, ...] = ("image",)
    views: int = 1

    def resolve_inputs(
        self,
        available_inputs: Mapping[str, InputInfo],
        inputs: str | Sequence[str] | None = None,
        *,
        views: int = 1,
    ) -> None:
        """Select image streams in the order expected by the loss.

        Args:
            available_inputs (Mapping[str, InputInfo]): Dataset input metadata.
            inputs (str | Sequence[str] | None): One key or ordered keys. Defaults to the only image stream.
            views (int): Number of draws stacked per row of a single stream.
        """
        images = [key for key, info in available_inputs.items() if info.modality == Modality.IMAGE]
        if inputs is None:
            if len(images) != 1:
                raise ConfigError(f"Set model.inputs to select an image from {images}.")
            names = tuple(images)
        else:
            names = normalize_input_names(inputs, field="model.inputs")
        if type(views) is not int or views < 1:
            raise ConfigError(f"views must be a positive integer, got {views!r}.")
        if len(names) == 1:
            if names[0] not in images:
                raise ConfigError(f"model.inputs must select an image from {images}, got {names[0]!r}.")
        elif views != 1:
            raise ConfigError("Multiple model.inputs cannot be combined with repeated views.")
        elif set(names) != set(images):
            raise ConfigError(f"model.inputs must cover all declared images {images}, got {list(names)}.")

        self.inputs = names
        self.views = views

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Restore dataset rows after the heads, leaving intermediate activations per image."""
        result = super().forward(inputs)
        count = len(self.inputs) * self.views
        if count == 1:
            return result

        rows = inputs[self.inputs[0]].shape[0]
        grouped = {}
        for name, output in result.outputs.items():
            if (
                not isinstance(output, Tensor)
                or not output.is_floating_point()
                or output.ndim != 2
                or output.shape[0] != rows * count
            ):
                raise ModelError(
                    f"Head '{name}' must return floating-point [{rows * count}, D] for {rows} groups of {count}."
                )
            grouped[name] = output.unflatten(0, (rows, count))
        return replace(result, outputs=grouped)

    def _image(self, inputs: Mapping[str, Any]) -> Tensor:
        if len(self.inputs) > 1:
            return _stack_images(inputs, self.inputs).flatten(0, 1)
        key = self.inputs[0]
        image = _image_tensor(inputs, key)
        if self.views == 1:
            return image
        if image.ndim != 5 or not image.is_floating_point() or image.shape[1] != self.views:
            raise ModelError(
                f"Expected floating-point [B, {self.views}, C, H, W] tensor for '{key}', "
                f"got shape {tuple(image.shape)} ({image.dtype})."
            )
        return image.flatten(0, 1)
