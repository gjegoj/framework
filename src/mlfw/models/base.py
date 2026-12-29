"""Model extension point and routing of public features to independent heads."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, ClassVar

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
from mlfw.models.adapters import is_adapter_layer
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

    initial_weight_overrides: ClassVar[Mapping[str, Any]] = {}
    """Constructor kwargs applied when building the architecture before strict checkpoint loading."""

    def __init__(self) -> None:
        super().__init__()
        self.heads = nn.ModuleDict()
        self.projection: nn.Module | None = None
        self._projection_out_features: int | None = None
        self._model_hooks: FeatureHooks | None = None
        self._exposed_features: tuple[str, ...] = ()
        self._head_routes: dict[str, _HeadRoute] = {}

    @property
    @abstractmethod
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        """Declare native features returned by ``extract_features`` (``None`` for a non-standard shape).

        When a model provides ``pooled``, the framework derives ``embedding`` from it
        using the optional shared projection. Use a distinct name for an independent branch.
        """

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

    def default_head(self, source: str, output_info: TensorInfo, in_features: int) -> Head:
        """Build the default prediction head when a task does not declare one explicitly."""
        feature = self.available_features.get(source)
        if output_info.layout != Layout.GLOBAL or (feature is not None and feature.layout != Layout.GLOBAL):
            raise ConfigError(f"No default head for source {str(source)!r} and {output_info.layout} prediction.")
        return LinearHead(in_features, output_info.channels)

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
            if FeatureKey.EMBEDDING in features:
                raise ConfigError("A model declaring 'pooled' cannot also declare 'embedding'. Rename one feature.")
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

    def expose_features(self, names: Sequence[str]) -> None:
        """Include additional declared model features in ``ModelOutput.features`` on every forward pass."""
        known = self.available_features
        unknown = sorted(set(names) - set(known))
        if unknown:
            raise ConfigError(f"Unknown model feature(s) {unknown}. Available: {sorted(map(str, known))}.")
        self._exposed_features = tuple(dict.fromkeys((*self._exposed_features, *names)))

    def refresh_feature_hooks(self) -> None:
        """Re-attach model and head feature hooks after in-place submodule replacement (e.g. adapter attach/merge)."""
        if self._model_hooks is not None:
            paths = self._model_hooks.paths
            self._model_hooks.remove()
            self._model_hooks = FeatureHooks(self, paths)
        for head_name, route in self._head_routes.items():
            if route.hooks is None:
                continue
            head_paths = route.hooks.paths
            route.hooks.remove()
            self._head_routes[head_name] = replace(route, hooks=FeatureHooks(self.heads[head_name], head_paths))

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
        known = self.available_features
        if source not in known:
            available = sorted(map(str, known))
            raise ConfigError(
                f"Head {name!r} references unknown model feature {str(source)!r}. Available: {available}."
            )
        hooks = FeatureHooks(head, features) if features else None
        self.heads[name] = head
        self._head_routes[name] = _HeadRoute(source=source, expected_in_features=in_features, hooks=hooks)

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Run all heads and include configured hooks and exposed features from the same pass."""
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

    def forward_heads(self, inputs: Mapping[str, Any], heads: Sequence[str]) -> dict[str, Tensor]:
        """Run feature extraction and only the requested task heads."""
        features = self.forward_features(inputs)
        return {name: self._forward_head(name, self.heads[name], features)[0] for name in heads}

    def forward_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        """Run feature extraction, shared projection, and model hooks without running heads."""
        return self._run_feature_pipeline(lambda: self.extract_features(inputs))

    def _run_feature_pipeline(self, extract: Callable[[], dict[str, Tensor]]) -> dict[str, Tensor]:
        if self._model_hooks is None:
            return self._project_features(extract())
        with self._model_hooks.collect() as intermediate_features:
            features = self._project_features(extract())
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

    def _project_features(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        if missing := self.feature_info.keys() - features.keys():
            raise ModelError(f"Model omitted declared features {sorted(missing)}.")
        if FeatureKey.POOLED not in features:
            return features
        if FeatureKey.EMBEDDING in features:
            raise ModelError("A model returning 'pooled' cannot also return 'embedding'. Rename one feature.")

        pooled = features[FeatureKey.POOLED]
        if not isinstance(pooled, Tensor) or pooled.ndim != 2:
            raise ModelError("Feature 'pooled' must be a [B,C] tensor.")
        embedding = pooled
        if self.projection is not None:
            embedding = self.projection(pooled)
            if not isinstance(embedding, Tensor) or embedding.ndim != 2 or embedding.shape[0] != pooled.shape[0]:
                actual = tuple(embedding.shape) if isinstance(embedding, Tensor) else type(embedding).__name__
                raise ModelError(f"Model projection must return a [{pooled.shape[0]}, D] tensor, got {actual}.")
        return {**features, FeatureKey.EMBEDDING: embedding}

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
                f"Head {head_name!r} source {str(route.source)!r} expected {route.expected_in_features} channels, "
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
        for name in self._exposed_features:
            if name not in features:
                available = sorted(map(str, features))
                raise ModelError(f"Unknown exposed feature '{name}'. Available: {available}.")
            selected[name] = features[name]
        return selected


def _image_tensor(inputs: Mapping[str, Any], key: str, *, views: int = 1) -> Tensor:
    image = inputs.get(key)
    if not isinstance(image, Tensor):
        raise ModelError(f"Expected a Tensor input named '{key}', got {type(image).__name__}. Inputs: {list(inputs)}.")
    valid_shape = image.ndim == 4 if views == 1 else (image.ndim == 5 and image.shape[1] == views)
    if not valid_shape or not image.is_floating_point():
        expected = "[B, C, H, W]" if views == 1 else f"[B, {views}, C, H, W]"
        raise ModelError(f"Expected floating-point {expected} for '{key}', got {tuple(image.shape)} ({image.dtype}).")
    return image


def _stack_images(inputs: Mapping[str, Any], names: tuple[str, ...]) -> Tensor:
    images = [_image_tensor(inputs, key) for key in names]
    first = images[0]
    for key, image in zip(names, images, strict=True):
        if image.shape != first.shape or image.dtype != first.dtype or image.device != first.device:
            raise ModelError(
                f"Input '{key}' ({tuple(image.shape)}, {image.dtype}, {image.device}) does not match "
                f"'{names[0]}' ({tuple(first.shape)}, {first.dtype}, {first.device})."
            )
    # CPU autocast cannot promote FP16 inputs under BF16. Stacking must preserve their dtype.
    with torch.autocast(device_type=first.device.type, enabled=False):
        return torch.stack(images, dim=1)


class ImageModel(Model):
    """Run a shared encoder over single images, repeated views or ordered image groups.

    Declare ``feature_info`` and implement ``encode_images``. The encoder sees one flat
    batch in row order. Only the head outputs regain the group axis.

    Use ``forward_features`` to inspect all available features. Calling the model
    returns task outputs and a selection of features. Call ``expose_features`` to
    include additional names from ``available_features`` on every forward pass.

    Example:
        >>> class MeanRGB(ImageModel):
        ...     feature_info: Mapping[str, TensorInfo] = {"pooled": TensorInfo(Layout.GLOBAL, 3)}
        ...
        ...     def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        ...         return {"pooled": images.mean(dim=(-2, -1))}
        >>> model = MeanRGB()
        >>> inputs = {"image": torch.rand(4, 3, 16, 16)}
        >>> assert model.forward_features(inputs)["pooled"].shape == (4, 3)
        >>> assert model(inputs).features["embedding"].shape == (4, 3)
        >>> model.expose_features(("pooled",))
        >>> assert model(inputs).features["pooled"].shape == (4, 3)
    """

    inputs: tuple[str, ...] = ("image",)
    views: int = 1
    _channels_last_inputs: bool = False

    @property
    def channels_last(self) -> bool:
        """Whether 2D convolution weights and image inputs are enabled for ``channels_last``."""
        return self._channels_last_inputs

    @abstractmethod
    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        """Return the declared features in input order for a floating-point ``[B, C, H, W]`` batch."""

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
        if not images:
            raise ConfigError(f"{type(self).__name__} requires at least one image input in data.inputs.")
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

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        """Keep all images from one dataset row adjacent in the encoder batch."""
        if len(self.inputs) > 1:
            images = _stack_images(inputs, self.inputs)
        else:
            images = _image_tensor(inputs, self.inputs[0], views=self.views)
        if len(self.inputs) > 1 or self.views > 1:
            images = images.flatten(0, 1)
        if self._channels_last_inputs:
            images = images.to(memory_format=torch.channels_last)
        return self.encode_images(images)

    def _unflatten_outputs(self, inputs: Mapping[str, Any], outputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
        count = len(self.inputs) * self.views
        if count == 1:
            return dict(outputs)

        rows = inputs[self.inputs[0]].shape[0]
        grouped: dict[str, Tensor] = {}
        for name, output in outputs.items():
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
        return grouped

    def forward_images(
        self,
        images: Tensor,
        *,
        heads: Sequence[str] | None = None,
    ) -> dict[str, Tensor]:
        """Run the shared encoder, projection, hooks, and selected heads on a single ``[B, C, H, W]`` batch.

        Bypasses training-time view/group batching without mutating ``self.views`` or ``self.inputs``.
        """
        if not isinstance(images, Tensor) or images.ndim != 4 or not images.is_floating_point():
            shape = tuple(images.shape) if isinstance(images, Tensor) else type(images).__name__
            dtype = f" ({images.dtype})" if isinstance(images, Tensor) else ""
            raise ModelError(f"Expected floating-point [B, C, H, W] image batch, got {shape}{dtype}.")
        features = self._run_feature_pipeline(lambda: self.encode_images(images))
        selected = self.heads.keys() if heads is None else heads
        return {name: self._forward_head(name, self.heads[name], features)[0] for name in selected}

    def forward_heads(self, inputs: Mapping[str, Any], heads: Sequence[str]) -> dict[str, Tensor]:
        """Run the shared encoder and only the requested task heads, preserving group layout."""
        return self._unflatten_outputs(inputs, super().forward_heads(inputs, heads))

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Restore dataset rows after the heads, leaving intermediate activations per image."""
        result = super().forward(inputs)
        if len(self.inputs) * self.views == 1:
            return result
        return replace(result, outputs=self._unflatten_outputs(inputs, result.outputs))


def enable_channels_last(model: Model) -> None:
    """Enable channels_last inputs and 2D convolution weights on an ImageModel, skipping PEFT tuner layers."""
    if not isinstance(model, ImageModel):
        raise ConfigError(
            f"training.channels_last requires an ImageModel, got {type(model).__name__}.",
        )
    _convert_conv_weights_channels_last(model)
    model._channels_last_inputs = True


def _convert_conv_weights_channels_last(module: nn.Module) -> None:
    if is_adapter_layer(module):
        return
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.utils.convert_conv2d_weight_memory_format(module, torch.channels_last)
        return
    for child in module.children():
        _convert_conv_weights_channels_last(child)
