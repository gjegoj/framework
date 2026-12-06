"""Image model backed by timm."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import timm
from timm.layers import SelectAdaptivePool2d
from torch import Tensor

from mlfw.core import ConfigError, Layout, ModelError, TensorInfo
from mlfw.models.base import FeatureKey, ImageModel
from mlfw.models.registry import model_registry


def _has_spatial_unpooled(encoder: Any) -> bool:
    if getattr(encoder, "output_fmt", "NCHW") != "NCHW":
        return False
    pool = getattr(encoder, "global_pool", None)
    head_pool = getattr(getattr(encoder, "head", None), "global_pool", None)
    return any(isinstance(module, SelectAdaptivePool2d) for module in (pool, head_pool))


@model_registry.register("timm")
class TimmModel(ImageModel):
    """Expose the native timm feature tensor and its headless pooled prediction."""

    def __init__(self, model_name: str, pretrained: bool = False, **options: Any) -> None:
        super().__init__()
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
        self._nhwc_unpooled = getattr(self.encoder, "output_fmt", None) == "NHWC"
        is_spatial = self._nhwc_unpooled or _has_spatial_unpooled(self.encoder)
        self._feature_info: dict[str, TensorInfo | None] = {
            FeatureKey.POOLED: TensorInfo(Layout.GLOBAL, getattr(self.encoder, "head_hidden_size", channels)),
            FeatureKey.UNPOOLED: TensorInfo(Layout.SPATIAL, channels) if is_spatial else None,
        }

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return self._feature_info

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        raw = self.encoder.forward_features(self._image(inputs))
        pooled = self.encoder.forward_head(raw, pre_logits=True)
        if not isinstance(raw, Tensor) or not isinstance(pooled, Tensor) or pooled.ndim != 2:
            raise ModelError("timm forward_features and forward_head must produce a feature Tensor and a [B,C] Tensor.")
        unpooled = raw.permute(0, 3, 1, 2) if self._nhwc_unpooled and raw.ndim == 4 else raw
        return {FeatureKey.UNPOOLED: unpooled, FeatureKey.POOLED: pooled}
