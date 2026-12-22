"""Image model backed by timm."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

import timm
from timm.layers import SelectAdaptivePool2d
from torch import Tensor

from mlfw.core import ConfigError, Layout, ModelError, TensorInfo
from mlfw.models.base import FeatureKey, ImageModel
from mlfw.models.registry import model_registry
from mlfw.models.weights import load_weights


def _has_spatial_unpooled(encoder: Any) -> bool:
    if getattr(encoder, "output_fmt", "NCHW") != "NCHW":
        return False
    pool = getattr(encoder, "global_pool", None)
    head_pool = getattr(getattr(encoder, "head", None), "global_pool", None)
    return any(isinstance(module, SelectAdaptivePool2d) for module in (pool, head_pool))


def _classifier_prefixes(encoder: Any) -> tuple[str, ...]:
    classifier = getattr(encoder, "default_cfg", {}).get("classifier")
    names = (
        (classifier,)
        if isinstance(classifier, str) and classifier
        else tuple(name for name in classifier if isinstance(name, str) and name)
        if isinstance(classifier, Sequence)
        else ()
    )
    existing = set(encoder.state_dict())
    prefixes: list[str] = []
    for name in names:
        parent = name.split(".", 1)[0]
        if "." in name and not any(key.startswith(f"{parent}.") for key in existing):
            prefixes.append(f"{parent}.")
        else:
            prefixes.append(f"{name}.")
    return tuple(dict.fromkeys(prefixes))


@model_registry.register("timm")
class TimmModel(ImageModel):
    """Expose the native timm feature tensor and its headless pooled prediction."""

    initial_weight_overrides: ClassVar[Mapping[str, Any]] = {
        "pretrained": False,
        "checkpoint_path": None,
    }

    def __init__(
        self,
        model_name: str,
        pretrained: bool = False,
        *,
        checkpoint_path: str | Path | None = None,
        **options: Any,
    ) -> None:
        super().__init__()
        if pretrained and checkpoint_path is not None:
            raise ConfigError("Specify either pretrained=True or checkpoint_path, not both.")
        for key in ("classes", "num_classes", "features_only"):
            if key in options:
                raise ConfigError(f"timm option '{key}' conflicts with model feature extraction.")
        if options.get("global_pool") == "":
            raise ConfigError("timm global_pool must produce a pooled embedding.")
        try:
            self.encoder: Any = timm.create_model(model_name, pretrained=pretrained, num_classes=0, **options)
        except (RuntimeError, ValueError, TypeError, KeyError, AssertionError) as exc:
            raise ConfigError(f"Could not build timm model '{model_name}': {exc}") from exc
        if not callable(getattr(self.encoder, "forward_head", None)) or not callable(
            getattr(self.encoder, "forward_features", None)
        ):
            raise ConfigError(f"timm model '{model_name}' must implement forward_features and forward_head.")
        channels = getattr(self.encoder, "num_features", None)
        if not isinstance(channels, int) or channels < 1:
            raise ConfigError(f"timm model '{model_name}' must expose a positive integer num_features.")
        if checkpoint_path is not None:
            load_weights(
                self.encoder,
                checkpoint_path,
                strip_prefixes=("encoder.",),
                ignored_prefixes=_classifier_prefixes(self.encoder),
            )
        self._model_name = model_name
        self._nhwc_unpooled = getattr(self.encoder, "output_fmt", None) == "NHWC"

    @cached_property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        channels = self.encoder.num_features
        is_spatial = self._nhwc_unpooled or _has_spatial_unpooled(self.encoder)
        return {
            FeatureKey.POOLED: TensorInfo(Layout.GLOBAL, getattr(self.encoder, "head_hidden_size", channels)),
            FeatureKey.UNPOOLED: TensorInfo(Layout.SPATIAL, channels) if is_spatial else None,
        }

    def infer_feature_info(self, source: str, tensor: Tensor) -> TensorInfo:
        """Reject blind NCHW probing on NHWC timm backbones where internal 4D layers may be channels-last."""
        if self._nhwc_unpooled and tensor.ndim == 4:
            raise ConfigError(
                f"Hooked feature '{source}' on NHWC timm model '{self._model_name}' produces 4D tensor "
                f"{tuple(tensor.shape)} whose axis order cannot be assumed to be NCHW; "
                "use built-in 'unpooled'/'pooled' features or a custom Model subclass.",
            )
        return super().infer_feature_info(source, tensor)

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        raw = self.encoder.forward_features(images)
        pooled = self.encoder.forward_head(raw, pre_logits=True)
        if not isinstance(raw, Tensor) or not isinstance(pooled, Tensor) or pooled.ndim != 2:
            raise ModelError("timm forward_features and forward_head must produce a feature Tensor and a [B,C] Tensor.")
        unpooled = raw.permute(0, 3, 1, 2) if self._nhwc_unpooled and raw.ndim == 4 else raw
        return {FeatureKey.UNPOOLED: unpooled, FeatureKey.POOLED: pooled}
