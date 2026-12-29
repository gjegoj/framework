"""Models, feature contracts, and prediction heads."""

from mlfw.models.adapters import Adapter, LoHaAdapter, LoKrAdapter, LoraAdapter, OftAdapter
from mlfw.models.base import FeatureKey, ImageModel, Model, enable_channels_last
from mlfw.models.heads import ConvHead, CosineHead, Head, LinearHead, MLPHead, PooledHead
from mlfw.models.registry import adapter_registry, head_registry, model_registry, projection_registry
from mlfw.models.smp import SmpModel
from mlfw.models.timm import TimmModel
from mlfw.models.weights import load_weights

__all__ = [
    "Adapter",
    "ConvHead",
    "CosineHead",
    "FeatureKey",
    "Head",
    "ImageModel",
    "LinearHead",
    "LoHaAdapter",
    "LoKrAdapter",
    "LoraAdapter",
    "MLPHead",
    "Model",
    "OftAdapter",
    "PooledHead",
    "SmpModel",
    "TimmModel",
    "adapter_registry",
    "enable_channels_last",
    "head_registry",
    "load_weights",
    "model_registry",
    "projection_registry",
]
