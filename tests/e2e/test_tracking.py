"""Tracked plots and a scalar-only control through the real config loader."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from unit.pipeline.test_tracking import RecordingTracker

from mlfw.config import load_config
from mlfw.core import Category, ComponentCatalog, ConfigError
from mlfw.pipeline import load_builtin_packages, run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


def test_native_plots_preserve_local_training(
    classification_config: Callable[[], Path], write_yaml: Callable[[str, str], Path], tmp_path: Path
) -> None:
    classification_config()
    scalar_path = write_yaml(
        "tracked.yaml",
        """extends: classification.yaml
tracking:
  team: {_target_: record}
tasks:
  shade:
    metrics:
      per_class_f1: {_target_: MulticlassF1Score, average: none}
""",
    )
    plots_path = write_yaml(
        "plots.yaml",
        """extends: tracked.yaml
tasks:
  shade:
    metrics:
      confusion: {_target_: MulticlassConfusionMatrix}
      roc: {_target_: MulticlassROC}
      precision_vs_recall: {_target_: MulticlassPrecisionRecallCurve}
""",
    )
    tracker = RecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)
    with pytest.raises(ConfigError, match=r"tasks\.shade\.metrics\.confusion.*tracking"):
        build_experiment(load_config(plots_path, ["tracking.team=null"]), catalog=catalog)

    control = run_experiment(load_config(scalar_path, ["tracking.team=null"]), catalog=catalog)
    tracked = run_experiment(
        load_config(
            plots_path, [f"run.output_dir={tmp_path}/tracked", f"callbacks.checkpoint.dirpath={tmp_path}/best"]
        ),
        catalog=catalog,
    )
    assert tracked.metrics == control.metrics
    assert control.best_checkpoint is not None and tracked.best_checkpoint is not None
    assert tracked.best_checkpoint.name == control.best_checkpoint.name == "best.ckpt"
    torch.testing.assert_close(
        torch.load(tracked.best_checkpoint, map_location="cpu", weights_only=False)["state_dict"],
        torch.load(control.best_checkpoint, map_location="cpu", weights_only=False)["state_dict"],
        rtol=0,
        atol=0,
    )
    assert {path.name for path in tracked.run_dir.iterdir()} == {"run.log", "config.yaml"}
    assert tracker.finishes == [False]
    assert len(tracker.matrices) == 3 and len(tracker.curves) == 12
    for stage, count in (("train", 12), ("val", 6), ("test", 6)):
        path = f"{stage}/shade"
        assert tracker.points(f"{stage}/loss") == [(control.metrics[f"{stage}/loss"], 3)]
        [(matrix, step)] = [(m, s) for title, m, s in tracker.matrices if title == f"{path}/confusion"]
        assert step == 3 and matrix.values.sum() == count
        assert matrix.xlabels == matrix.ylabels == ("dark", "bright")
        for index, name in enumerate(("dark", "bright")):
            key = f"{path}/per_class_f1_{index}"
            assert tracker.series[key] == (f"{path}/per_class_f1", name)
            assert tracker.points(key) == [(control.metrics[key], 3)]
            axes = {(title, line.xaxis, line.yaxis, s) for title, label, line, s in tracker.curves if label == name}
            assert (f"{path}/roc", "False Positive Rate", "True Positive Rate", 3) in axes
            assert (f"{path}/precision_vs_recall", "Recall", "Precision", 3) in axes
