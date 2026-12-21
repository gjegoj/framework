"""Offline behavior of the ClearML destination."""

import math
import sys
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from typer.testing import CliRunner

from mlfw.cli import create_app
from mlfw.config import ComponentConfig, MetricConfig, format_config_yaml, load_config
from mlfw.core import Category, ComponentCatalog, ConfigError, FrameworkError
from mlfw.pipeline import load_builtin_packages, run_experiment, validate_experiment
from mlfw.pipeline.build import build_experiment
from unit.pipeline.test_build import make_config


def test_clearml_starts_only_at_run_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(tmp_path)
    config.tracking["team"] = ComponentConfig(target="clearml", project_name="colors", task_name="trial")
    path = tmp_path / "tracked.yaml"
    path.write_text(format_config_yaml(config))
    monkeypatch.setitem(sys.modules, "clearml", None)
    catalog = load_builtin_packages(ComponentCatalog())
    app = create_app(catalog)
    for args in [["list", "tracking"], ["inspect", "tracking", "clearml"], ["validate", str(path)]]:
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.stdout
        assert "clearml" in result.stdout
    assert "team" in build_experiment(load_config(path), catalog=catalog).trackers
    assert build_experiment(load_config(path, ["tracking.team=null"]), catalog=catalog).trackers == {}
    with pytest.raises(ConfigError, match=r"tracking.team.*clearml"):
        run_experiment(config, catalog=catalog)
    config.tracking["team"] = ComponentConfig(target="clearml", project_name="colors", task_name="x", tag="typo")
    with pytest.raises(ConfigError, match=r"tracking.team.*tag"):
        validate_experiment(config, catalog=catalog)


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> Mock:
    task_class = Mock()
    module = Mock(Task=task_class)
    monkeypatch.setitem(sys.modules, "clearml", module)
    task = module.Task.init.return_value
    task.id = "task-id"
    params = {"training/optimizer/lr": "0.1", "transforms/train/steps": '[{"_target_": "ToTensorV2"}]'}
    task.get_parameters.return_value = params
    module.Task.current_task.return_value = None
    module.Task.is_offline.return_value = False
    module.Task.get_task.return_value.get_parameters.return_value = {**params, "extra/key": "42"}
    return task_class


def test_task_init_start_and_finish_are_independent(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "trial", tags=["resnet"])
    config = {"training": {"optimizer": {"lr": 0.1}}, "transforms": {"train": {"steps": [{"_target_": "ToTensorV2"}]}}}
    for failed in [False, True]:
        task = sdk.init.return_value
        tracker.start(config)
        sdk.set_random_seed.assert_called_once_with(None)
        sdk.init.assert_called_once_with(
            project_name="colors",
            task_name="trial",
            tags=["resnet"],
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
            auto_connect_arg_parser=False,
            auto_resource_monitoring=True,
            auto_connect_streams=True,
        )
        task.get_logger.assert_called_once_with()
        task.set_parameters_as_dict.assert_called_once_with(config)
        sdk.get_task.assert_called_once_with(task_id="task-id")
        tracker.finish(failed=failed)
        tracker.finish(failed=failed)
        status = call.mark_failed(ignore_errors=False) if failed else call.mark_completed(ignore_errors=False)
        assert task.method_calls[-3:] == [call.flush(wait_for_uploads=True), status, call.close()]
        task.close.assert_called_once()
        sdk.reset_mock()
        sdk.current_task.return_value = None
        sdk.is_offline.return_value = False

    sdk.is_offline.return_value = True
    tracker.start(config)
    sdk.get_task.assert_not_called()
    tracker.finish(failed=False)


def test_rejected_edit_preserves_previous_run_and_closes_both_tasks(tmp_path: Path, sdk: Mock) -> None:
    from unit.pipeline.test_tracking import RecordingTracker

    catalog = load_builtin_packages(ComponentCatalog())
    peer = RecordingTracker()
    catalog.registry(Category.TRACKING).register("record")(lambda: peer)
    config = make_config(tmp_path)
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", monitor="val/loss")
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None
    checkpoint = result.best_checkpoint.read_bytes()
    path = result.run_dir / "config.yaml"
    previous = path.read_bytes()
    config.tracking = {
        "one": ComponentConfig(target="record"),
        "team": ComponentConfig(target="clearml", project_name="colors", task_name="team"),
    }
    task = sdk.init.return_value
    sdk.get_task.return_value.get_parameters.return_value = {}
    with (
        patch("lightning.Trainer.fit") as fit,
        pytest.raises(FrameworkError, match=r"tracking\.team.*configuration"),
    ):
        run_experiment(config, catalog=catalog)
    fit.assert_not_called()
    assert peer.finishes == [True]
    task.close.assert_called_once()
    task.mark_failed.assert_called_once_with(ignore_errors=False)
    assert path.read_bytes() == previous
    assert result.best_checkpoint.read_bytes() == checkpoint


def test_second_clearml_destination_fails_fast_and_closes_first(tmp_path: Path, sdk: Mock) -> None:
    config = make_config(tmp_path)
    config.tracking = {
        name: ComponentConfig(target="clearml", project_name="colors", task_name=name) for name in ("one", "team")
    }
    first = sdk.init.return_value
    sdk.current_task.side_effect = [None, first]
    with (
        patch("lightning.Trainer.fit") as fit,
        pytest.raises(ConfigError, match=r"tracking\.team.*active task"),
    ):
        run_experiment(config)
    fit.assert_not_called()
    first.mark_failed.assert_called_once_with(ignore_errors=False)
    first.close.assert_called_once()


@pytest.mark.parametrize("operation", ["set_parameters_as_dict", "flush", "mark_completed"])
def test_failed_sdk_call_always_closes_handle(sdk: Mock, operation: str) -> None:
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "trial")
    task = sdk.init.return_value
    getattr(task, operation).side_effect = RuntimeError("denied")
    with pytest.raises(RuntimeError, match="denied"):
        try:
            tracker.start({"lr": 0.1})
        finally:
            tracker.finish(failed=operation == "set_parameters_as_dict")
    task.close.assert_called_once()


@pytest.mark.parametrize("project, name, tags", [(" ", "a", []), ("p", "", []), ("p", "a", "foo"), ("p", "a", [" "])])
def test_clearml_rejects_bad_names_and_tags(project: str, name: str, tags: list[str] | str) -> None:
    from mlfw.tracking import ClearMLTracker

    with pytest.raises(ConfigError):
        ClearMLTracker(project, name, tags)


def test_scalar_identity_survives_rendering(sdk: Mock, caplog: pytest.LogCaptureFixture) -> None:
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "trial")
    tracker.start({"lr": 0.1})
    tracker.log_scalar("val/label/f1_0", 1.0, step=6, class_series=("val/label/f1", "red"))
    tracker.log_scalar("val/age/mae_0", 0.0, step=6)
    tracker.log_scalar("val/age/pearson", float("nan"), step=6)
    tracker.log_scalar("val/age/mse", 2 / 3, step=6)
    tracker.log_scalar("test/id/verification/threshold", 0.8, step=8)
    tracker.log_scalar("lr-SGD", 0.1, step=0)
    tracker.log_scalar("lr", 0.05, step=0)
    tracker.log_scalar("lr/shared", 0.001, step=1)
    tracker.log_scalar("lr/breed", 0.01, step=1)
    tracker.log_scalar("lr-AdamW/shared", 0.001, step=2)
    tracker.log_scalar("lr-AdamW/breed", 0.01, step=2)
    tracker.log_scalar("lr/shared-momentum", 0.95, step=1)
    tracker.log_scalar("lr/shared-weight_decay", 0.01, step=1)
    tracker.log_scalar("custom/key", 3.5, step=1)
    reporter = sdk.init.return_value.get_logger.return_value
    assert reporter.report_scalar.call_args_list == [
        call(title="val/label/f1", series="red", value=1.0, iteration=6),
        call(title="age/mae_0", series="val", value=0.0, iteration=6),
        call(title="age/mse", series="val", value=2 / 3, iteration=6),
        call(title="id/verification/threshold", series="test", value=0.8, iteration=8),
        call(title="lr-SGD", series="value", value=0.1, iteration=0),
        call(title="lr", series="value", value=0.05, iteration=0),
        call(title="lr", series="shared", value=0.001, iteration=1),
        call(title="lr", series="breed", value=0.01, iteration=1),
        call(title="lr-AdamW", series="shared", value=0.001, iteration=2),
        call(title="lr-AdamW", series="breed", value=0.01, iteration=2),
        call(title="lr/shared-momentum", series="value", value=0.95, iteration=1),
        call(title="lr/shared-weight_decay", series="value", value=0.01, iteration=1),
        call(title="custom/key", series="value", value=3.5, iteration=1),
    ]
    assert all(text in caplog.text for text in ["task-id", "val/age/pearson", "nan", "6"])


def test_reduced_loss_and_undefined_pearson_match_lightning(tmp_path: Path, sdk: Mock) -> None:
    from unit.pipeline.test_tracking import _regression_run

    catalog = load_builtin_packages(ComponentCatalog())
    config = _regression_run(tmp_path, catalog)
    config.data.loader.batch_size = 2
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.0)
    config.training.max_epochs = 1
    config.training = config.training.model_copy(update={"num_sanity_val_steps": 0})
    config.tasks["label"].metrics.update(
        mse=MetricConfig(target="MeanSquaredError"), pearson=MetricConfig(target="PearsonCorrCoef")
    )
    (tmp_path / "data.csv").write_text(
        "feature,label,split\n0,1,train\n0,2,train\n0,1,val\n0,1,val\n0,2,val\n0,-1,test\n0,0,test\n0,1,test\n"
    )
    config.tracking["team"] = ComponentConfig(target="clearml", project_name="colors", task_name="trial")
    result = run_experiment(config, catalog=catalog)
    assert result.metrics["val/loss"] == 2.0
    assert math.isnan(result.metrics["test/label/pearson"])
    calls = sdk.init.return_value.get_logger.return_value.report_scalar.call_args_list
    assert call(title="loss", series="val", value=2.0, iteration=1) in calls
    assert call(title="label/mse", series="test", value=pytest.approx(2 / 3), iteration=1) in calls
    assert all(point.kwargs["title"] != "label/pearson" for point in calls)


def test_clearml_renders_supplied_axes_and_preserves_rows(sdk: Mock) -> None:
    import torch

    from mlfw.core import Curve, Matrix
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "trial")
    tracker.start({"lr": 0.1})
    reporter = sdk.init.return_value.get_logger.return_value
    tracker.log_curve(
        "age",
        "model",
        Curve(
            x=torch.tensor([2.0, 4.0], dtype=torch.bfloat16, requires_grad=True),
            y=torch.tensor([0.25, 1.0], dtype=torch.bfloat16, requires_grad=True),
            xaxis="Years",
            yaxis="Rate",
        ),
        step=3,
    )
    scatter = reporter.report_scatter2d.call_args.kwargs
    assert scatter.pop("scatter").tolist() == [[2, 0.25], [4, 1]]
    assert scatter == dict(title="age", series="model", iteration=3, mode="lines", xaxis="Years", yaxis="Rate")
    reporter.report_confusion_matrix.assert_not_called()
    matrix = Matrix(
        values=torch.tensor([[1.0, 7.0, 0.0], [3.0, 0.0, 9.0]], dtype=torch.bfloat16, requires_grad=True),
        xaxis="True",
        yaxis="Outcome",
        xlabels=("cat", "dog", "fox"),
        ylabels=("incorrect", "correct"),
    )
    tracker.log_matrix("outcomes/counts", matrix, step=3)
    reporter.report_scatter2d.assert_called_once()
    reporter.report_confusion_matrix.assert_called_once()
    heatmap = reporter.report_confusion_matrix.call_args.kwargs
    assert heatmap.pop("matrix").tolist() == [[1, 7, 0], [3, 0, 9]]
    assert heatmap == dict(
        title="outcomes/counts",
        series="value",
        iteration=3,
        xaxis="True",
        yaxis="Outcome",
        yaxis_reversed=True,
        xlabels=["cat", "dog", "fox"],
        ylabels=["incorrect", "correct"],
        extra_layout={"texttemplate": "%{z:.3f}"},
    )
    tracker.log_matrix(
        "outcomes/int_counts",
        Matrix(values=torch.tensor([[1, 2], [3, 4]]), xaxis="Pred", yaxis="True"),
        step=3,
    )
    assert reporter.report_confusion_matrix.call_args.kwargs["extra_layout"] is None
