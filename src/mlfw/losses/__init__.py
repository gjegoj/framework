"""Loss modules registered on import."""

from mlfw.losses.binary import BinaryCrossEntropyLoss
from mlfw.losses.binned import ExpectationLoss, HLGaussLoss, TwoHotLoss, as_bin_centers, expected_bin_value
from mlfw.losses.composite import CompositeLoss, iter_loss_terms
from mlfw.losses.cross_entropy import CrossEntropyLoss
from mlfw.losses.focal import FocalLoss
from mlfw.losses.metric_learning import ArcFaceLoss, CosineArcFaceLoss
from mlfw.losses.registry import loss_registry

__all__ = [
    "ArcFaceLoss",
    "BinaryCrossEntropyLoss",
    "CompositeLoss",
    "CosineArcFaceLoss",
    "CrossEntropyLoss",
    "ExpectationLoss",
    "FocalLoss",
    "HLGaussLoss",
    "TwoHotLoss",
    "as_bin_centers",
    "expected_bin_value",
    "iter_loss_terms",
    "loss_registry",
]
