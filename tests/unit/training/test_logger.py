"""Lightning scalar delivery uses the experiment step for staged measurements."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch

import torch
from lightning import LightningModule
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from mlfw.core import Curve, ExperimentTracker, Matrix
from mlfw.training import TrackerLogger


def test_staged_step_matches_plots_and_callbacks_keep_step_zero(tmp_path: Path) -> None:
    tracker = Mock(spec=ExperimentTracker)
    module = Mock(spec=LightningModule, global_step=2)
    logger = TrackerLogger("team", tracker, module, tmp_path)
    tensor_payload: dict[str, Any] = {"val/loss": torch.tensor(1.5), "epoch": 0}
    logger.log_metrics(tensor_payload, step=1)
    logger.log_metrics({"lr-SGD": 0.1}, step=0)
    logger.log_metrics({"lr/backbone": 0.05})
    assert tracker.log_scalar.call_args_list == [
        call("val/loss", 1.5, step=2, class_series=None),
        call("lr-SGD", 0.1, step=0, class_series=None),
        call("lr/backbone", 0.05, step=2, class_series=None),
    ]
    assert type(tracker.log_scalar.call_args_list[0].args[1]) is float
    curve = Curve(x=torch.tensor([0.0, 1.0]), y=torch.tensor([0.0, 1.0]), xaxis="X", yaxis="Y")
    matrix = Matrix(values=torch.eye(2), xaxis="Pred", yaxis="True")
    logger.log_curve("val/label/roc", "red", curve, step=2)
    logger.log_matrix("val/label/confusion", matrix, step=2)
    tracker.log_curve.assert_called_once_with("val/label/roc", "red", curve, step=2)
    tracker.log_matrix.assert_called_once_with("val/label/confusion", matrix, step=2)
    with patch.object(rank_zero_only, "rank", 1):
        logger.log_metrics({"val/loss": 0.7}, step=3)
        logger.log_curve("val/label/roc", "red", curve, step=3)
        logger.log_matrix("val/label/confusion", matrix, step=3)
    assert tracker.log_scalar.call_count == 3
    assert tracker.log_curve.call_count == 1
    assert tracker.log_matrix.call_count == 1
