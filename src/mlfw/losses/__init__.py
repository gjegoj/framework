"""Registered losses and compatibility checks across loss families."""

from torch import nn

from mlfw.core import ConfigError
from mlfw.losses.classification import BinaryCrossEntropyLoss, CrossEntropyLoss, FocalLoss
from mlfw.losses.composite import CompositeLoss, iter_loss_terms
from mlfw.losses.contrastive import ContrastiveLoss, InfoNCELoss, NTXentLoss, TripletMarginLoss
from mlfw.losses.distillation import CosineDistanceLoss, DistillationLoss, LogitKLLoss
from mlfw.losses.metric_learning import ArcFaceLoss, CosineArcFaceLoss
from mlfw.losses.ranking import MarginRankingLoss, RankingLoss, RankNetLoss
from mlfw.losses.registry import loss_registry
from mlfw.losses.regression import (
    BinnedRegressionLoss,
    ExpectationLoss,
    HLGaussLoss,
    TwoHotLoss,
    as_bin_centers,
    expected_bin_value,
)

__all__ = [
    "ArcFaceLoss",
    "BinaryCrossEntropyLoss",
    "BinnedRegressionLoss",
    "CompositeLoss",
    "ContrastiveLoss",
    "CosineArcFaceLoss",
    "CosineDistanceLoss",
    "CrossEntropyLoss",
    "DistillationLoss",
    "ExpectationLoss",
    "FocalLoss",
    "HLGaussLoss",
    "InfoNCELoss",
    "LogitKLLoss",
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
    "validate_distillation_loss",
    "validate_supervised_loss",
]


_SYMMETRIC_TORCH_DISTANCES = (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss)


def validate_distillation_loss(loss: nn.Module, *, path: str) -> None:
    """Accept ``DistillationLoss`` subclasses and symmetric PyTorch distances with scalar reduction."""
    if not isinstance(loss, (DistillationLoss, *_SYMMETRIC_TORCH_DISTANCES)):
        hint = (
            " Use '_target_: logit_kl' instead."
            if isinstance(loss, nn.KLDivLoss)
            else " Subclass mlfw.losses.DistillationLoss for custom distillation losses."
        )
        raise ConfigError(f"{path}: {type(loss).__name__} is not a compatible distillation loss.{hint}")
    if hasattr(loss, "reduction") and loss.reduction not in ("mean", "sum"):
        raise ConfigError(f"{path}.reduction must produce a scalar. Use 'mean' or 'sum'.")


def validate_supervised_loss(loss: nn.Module, *, context: str, binary: bool = False) -> None:
    """Check every supervised loss term, including shape alignment requirements for single-logit tasks."""
    for path, term in iter_loss_terms(loss):
        # Native three-argument losses can also enter through the torch.nn fallback or a dotted path.
        if isinstance(
            term,
            (
                BinnedRegressionLoss,
                ContrastiveLoss,
                DistillationLoss,
                RankingLoss,
                nn.TripletMarginLoss,
                nn.TripletMarginWithDistanceLoss,
                nn.MarginRankingLoss,
            ),
        ):
            raise ConfigError(f"{context} does not accept {type(term).__name__} at {path}.")
        if binary and isinstance(term, nn.BCEWithLogitsLoss):
            raise ConfigError(
                f"{context} does not accept raw torch.nn.BCEWithLogitsLoss at {path}. "
                "Use '_target_: bce' for shape alignment and ignore_index support."
            )
