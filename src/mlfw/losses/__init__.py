"""Loss modules registered on import."""

from mlfw.losses.focal import FocalLoss
from mlfw.losses.registry import loss_registry

__all__ = [
    "FocalLoss",
    "loss_registry",
]
