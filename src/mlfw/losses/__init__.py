"""Loss modules registered on import."""

from mlfw.losses.binary import BinaryCrossEntropyLoss
from mlfw.losses.composite import CompositeLoss
from mlfw.losses.cross_entropy import CrossEntropyLoss
from mlfw.losses.focal import FocalLoss
from mlfw.losses.registry import loss_registry

__all__ = [
    "BinaryCrossEntropyLoss",
    "CompositeLoss",
    "CrossEntropyLoss",
    "FocalLoss",
    "loss_registry",
]
