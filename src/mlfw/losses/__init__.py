"""Loss modules registered on import."""

from mlfw.losses.classification import BinaryCrossEntropyLoss, CrossEntropyLoss, FocalLoss
from mlfw.losses.composite import CompositeLoss, iter_loss_terms
from mlfw.losses.contrastive import ContrastiveLoss, InfoNCELoss, NTXentLoss, TripletMarginLoss
from mlfw.losses.metric_learning import ArcFaceLoss, CosineArcFaceLoss
from mlfw.losses.ranking import MarginRankingLoss, RankingLoss, RankNetLoss
from mlfw.losses.registry import loss_registry
from mlfw.losses.regression import ExpectationLoss, HLGaussLoss, TwoHotLoss, as_bin_centers, expected_bin_value
from mlfw.losses.validation import validate_supervised_loss

__all__ = [
    "ArcFaceLoss",
    "BinaryCrossEntropyLoss",
    "CompositeLoss",
    "ContrastiveLoss",
    "CosineArcFaceLoss",
    "CrossEntropyLoss",
    "ExpectationLoss",
    "FocalLoss",
    "HLGaussLoss",
    "InfoNCELoss",
    "MarginRankingLoss",
    "NTXentLoss",
    "RankNetLoss",
    "RankingLoss",
    "TripletMarginLoss",
    "TwoHotLoss",
    "as_bin_centers",
    "expected_bin_value",
    "iter_loss_terms",
    "loss_registry",
    "validate_supervised_loss",
]
