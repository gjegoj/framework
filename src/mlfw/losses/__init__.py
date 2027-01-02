"""Registered losses and compatibility checks across loss families."""

from __future__ import annotations

from typing import TYPE_CHECKING

from segmentation_models_pytorch import losses as smp_losses
from torch import nn

from mlfw.core import ConfigError
from mlfw.losses.classification import (
    AsymmetricLoss,
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
    FocalLoss,
    LogitAdjustmentLoss,
    LogitNormLoss,
)
from mlfw.losses.composite import CompositeLoss, iter_loss_terms
from mlfw.losses.contrastive import ContrastiveLoss, InfoNCELoss, NTXentLoss, SigLIPLoss, TripletMarginLoss
from mlfw.losses.distillation import CosineDistanceLoss, DistillationLoss, LogitKLLoss
from mlfw.losses.hierarchical import HierarchicalLoss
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

if TYPE_CHECKING:
    from mlfw.core import TargetInfo

__all__ = [
    "ArcFaceLoss",
    "AsymmetricLoss",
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
    "HierarchicalLoss",
    "InfoNCELoss",
    "LogitAdjustmentLoss",
    "LogitKLLoss",
    "LogitNormLoss",
    "MarginRankingLoss",
    "NTXentLoss",
    "RankNetLoss",
    "RankingLoss",
    "SigLIPLoss",
    "TripletMarginLoss",
    "TwoHotLoss",
    "as_bin_centers",
    "expected_bin_value",
    "handles_all_ignored",
    "iter_loss_terms",
    "loss_registry",
    "validate_distillation_loss",
    "validate_supervised_loss",
]


_SYMMETRIC_TORCH_DISTANCES = (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss)
_SMP_MASK_LOSSES = (smp_losses.DiceLoss, smp_losses.JaccardLoss)
_MASK_LOSSES = (
    AsymmetricLoss,
    CrossEntropyLoss,
    BinaryCrossEntropyLoss,
    FocalLoss,
    HierarchicalLoss,
    LogitAdjustmentLoss,
    LogitNormLoss,
    *_SMP_MASK_LOSSES,
)


def handles_all_ignored(loss: nn.Module, *, ignore_index: int) -> bool:
    """Return True when every leaf loss returns finite zero loss and grad on all-ignored targets."""
    for _, term in iter_loss_terms(loss):
        if type(term) not in _MASK_LOSSES or term.ignore_index != ignore_index:
            return False
        if type(term) in _SMP_MASK_LOSSES and (
            term.from_logits is not True
            or term.log_loss is not False
            or term.classes is not None
            or term.class_weights is not None
            or term.eps != 1e-7
            or term.smooth != 0.0
        ):
            return False
    return True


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


def validate_supervised_loss(
    loss: nn.Module,
    *,
    context: str,
    binary: bool = False,
    target_info: TargetInfo | None = None,
    logit_mode: str | None = None,
) -> None:
    """Check every supervised loss term, including shape alignment and hierarchical task compatibility."""
    if binary and logit_mode is not None and logit_mode != "binary":
        raise ConfigError(f"{context}: conflicting validation flags binary=True and logit_mode={logit_mode!r}.")
    effective_mode = "binary" if binary else logit_mode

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
        if effective_mode == "binary" and isinstance(term, nn.BCEWithLogitsLoss):
            raise ConfigError(
                f"{context} does not accept raw torch.nn.BCEWithLogitsLoss at {path}. "
                "Use '_target_: bce' for shape alignment and ignore_index support."
            )
        if effective_mode == "multiclass" and isinstance(term, AsymmetricLoss):
            raise ConfigError(
                f"{context} does not accept AsymmetricLoss at {path}: "
                "requires logit_mode='binary' or 'multilabel', got 'multiclass'."
            )
        if effective_mode in ("binary", "multilabel") and isinstance(term, (LogitNormLoss, LogitAdjustmentLoss)):
            raise ConfigError(
                f"{context} does not accept {type(term).__name__} at {path}: "
                f"requires logit_mode='multiclass', got {effective_mode!r}."
            )
        if (
            target_info is not None
            and isinstance(term, LogitAdjustmentLoss)
            and target_info.num_classes is not None
            and term.num_classes != target_info.num_classes
        ):
            raise ConfigError(
                f"{context} at {path}: LogitAdjustmentLoss has {term.num_classes} classes, "
                f"expected {target_info.num_classes} to match task target."
            )
        if (target_info is not None or effective_mode is not None) and isinstance(term, HierarchicalLoss):
            if effective_mode != "multiclass":
                raise ConfigError(
                    f"{context} does not accept HierarchicalLoss at {path}: "
                    f"requires logit_mode='multiclass', got {effective_mode!r}."
                )
            if target_info is not None:
                if target_info.classes is None or term.leaf_classes != target_info.classes:
                    actual = None if target_info.classes is None else list(target_info.classes)
                    raise ConfigError(
                        f"{context} at {path}: HierarchicalLoss leaf_classes {list(term.leaf_classes)} "
                        f"do not match task classes {actual}."
                    )
                expected_ignore = -100 if target_info.ignore_index is None else target_info.ignore_index
                if term.ignore_index != expected_ignore:
                    raise ConfigError(
                        f"{context} at {path}: HierarchicalLoss ignore_index={term.ignore_index} "
                        f"does not match task ignore_index={expected_ignore}."
                    )
