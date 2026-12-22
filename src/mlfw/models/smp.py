"""Image model backed by segmentation-models-pytorch."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cached_property, partial
from pathlib import Path
from typing import Any, ClassVar

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.base.heads import SegmentationHead
from segmentation_models_pytorch.base.initialization import initialize_head
from segmentation_models_pytorch.decoders.dpt.decoder import DPTSegmentationHead
from torch import Tensor, nn

from mlfw.core import ConfigError, Layout, ModelError, TensorInfo
from mlfw.models.base import FeatureKey, ImageModel
from mlfw.models.heads import Head
from mlfw.models.registry import model_registry
from mlfw.models.weights import load_weights

_SMP_IGNORED_HEAD_PREFIXES = ("segmentation_head.", "classification_head.", "heads.", "projection.")


class _SmpHead(SegmentationHead, Head):
    """Use the native SMP sequential head as a framework prediction head."""


class _DPTHead(DPTSegmentationHead, Head):
    """Preserve DPT's native dropout, projection and final interpolation."""


def _build_native_head_factory(native: Any) -> tuple[int, Callable[..., Head]]:
    head = native.segmentation_head
    if isinstance(head, DPTSegmentationHead):
        factory: Callable[..., Head] = _DPTHead
        conv, scale = head.head[0], head.upsampling_factor
    else:
        factory = _SmpHead
        conv = head[0]
        scale = head[1].scale_factor if isinstance(head[1], nn.Upsample) else 1
    return int(conv.in_channels), partial(factory, kernel_size=conv.kernel_size[0], upsampling=scale, activation=None)


@model_registry.register("smp")
class SmpModel(ImageModel):
    """Share one SMP encoder pass between the native decoder and a pooled image feature.

    With DPT, DINOv3 features use the backbone's final LayerNorm at each selected stage.
    Earlier v3 checkpoints trained on unnormalized stages have the same weight keys
    but can produce different predictions.
    """

    initial_weight_overrides: ClassVar[Mapping[str, Any]] = {
        "encoder_weights": None,
        "checkpoint_path": None,
    }

    def __init__(
        self,
        arch: str,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        *,
        checkpoint_path: str | Path | None = None,
        **options: Any,
    ) -> None:
        super().__init__()
        if encoder_weights is not None and checkpoint_path is not None:
            raise ConfigError("Specify either encoder_weights or checkpoint_path, not both.")
        for key in ("classes", "num_classes", "aux_params", "activation"):
            if key in options:
                raise ConfigError(
                    f"SMP option '{key}' conflicts with framework prediction heads; models must output raw logits."
                )
        try:
            native = smp.create_model(
                arch, classes=1, encoder_name=encoder_name, encoder_weights=encoder_weights, **options
            )
        except (RuntimeError, ValueError, TypeError, KeyError, AssertionError) as exc:
            raise ConfigError(
                f"Could not build SMP architecture '{arch}' with encoder '{encoder_name}': {exc}"
            ) from exc
        self.encoder = native.encoder
        self.decoder = native.decoder
        self._stride = native.encoder.output_stride if native.requires_divisible_input_shape else 1

        self._dpt = isinstance(native, smp.DPT)
        encoder_config = self.encoder.model.pretrained_cfg if self._dpt else {}
        self._normalize_dinov3_stages = "_dinov3" in encoder_config.get("architecture", "")

        self._decoder_channels, self._new_head = _build_native_head_factory(native)
        if checkpoint_path is not None:
            load_weights(self, checkpoint_path, ignored_prefixes=_SMP_IGNORED_HEAD_PREFIXES)

    @cached_property
    def feature_info(self) -> Mapping[str, TensorInfo]:
        return {
            FeatureKey.DECODER: TensorInfo(Layout.SPATIAL, self._decoder_channels),
            FeatureKey.POOLED: TensorInfo(Layout.GLOBAL, self.encoder.out_channels[-1]),
        }

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        if any(size % self._stride for size in images.shape[-2:]):
            raise ModelError(f"SMP height and width must be divisible by {self._stride}, got {images.shape[-2:]}.")
        if self._dpt:
            stages, prefix_tokens = self.encoder(images)
            if self._normalize_dinov3_stages:
                # SMP returns unnormalized stages. DINOv3 applies the same learned norm to every token.
                norm = self.encoder.model.norm
                stages = [norm(stage.movedim(1, -1)).movedim(-1, 1) for stage in stages]
                prefix_tokens = [norm(tokens) if tokens is not None else None for tokens in prefix_tokens]
            decoded = self.decoder(stages, prefix_tokens)
        else:
            stages = self.encoder(images)
            decoded = self.decoder(stages)
        return {FeatureKey.DECODER: decoded, FeatureKey.POOLED: stages[-1].mean(dim=(-2, -1))}

    def default_head(self, source: str, output_info: TensorInfo, in_features: int) -> Head:
        if source == FeatureKey.DECODER and output_info.layout == Layout.SPATIAL:
            native = self._new_head(in_channels=in_features, out_channels=output_info.channels)
            initialize_head(native)
            return native
        return super().default_head(source, output_info, in_features)
