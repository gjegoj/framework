"""Compatibility checks across loss families."""

from torch import nn

from mlfw.core import ConfigError
from mlfw.losses.composite import iter_loss_terms
from mlfw.losses.contrastive import ContrastiveLoss
from mlfw.losses.ranking import RankingLoss


def validate_supervised_loss(loss: nn.Module, *, context: str, binary: bool = False) -> None:
    """Check every supervised loss term, including shape alignment requirements for single-logit tasks."""
    for path, term in iter_loss_terms(loss):
        # Native three-argument losses can also enter through the torch.nn fallback or a dotted path.
        if isinstance(
            term,
            (
                ContrastiveLoss,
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
