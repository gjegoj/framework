"""Offline behavior of the ClearML destination."""

import math
import sys
from pathlib import Path
from typing import Any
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


def test_task_init_start_and_finish_are_independent(sdk: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from mlfw.tracking import ClearMLTracker

    monkeypatch.setattr(sys, "argv", ["/venv/bin/mlfw", "train", "configs/classification.yaml"])
    tracker = ClearMLTracker("colors", "trial", tags=["resnet"])
    expected = {
        "training": {"optimizer": {"lr": 0.1}},
        "transforms": {"train": {"steps": [{"_target_": "ToTensorV2"}]}},
    }
    config = {**expected, "distillation": None, "export": {}}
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
        task.get_logger.assert_not_called()
        task.set_parameters_as_dict.assert_called_once_with(expected)
        task.set_user_properties.assert_called_once_with(command="mlfw train configs/classification.yaml")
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
    config.run.resume = result.best_checkpoint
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


@pytest.mark.parametrize(
    "project, name, tags",
    [
        (" ", "a", []),
        ("p", "", []),
        ("p", "a", "foo"),
        ("p", "a", [True]),
        ("p", "a", [float("nan")]),
        ("p", "a", [{}]),
    ],
)
def test_clearml_rejects_bad_names_and_tags(project: str, name: str, tags: Any) -> None:
    from mlfw.tracking import ClearMLTracker

    with pytest.raises(ConfigError):
        ClearMLTracker(project, name, tags)


def test_clearml_filters_empty_and_deduplicates_tags() -> None:
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("p", "a", tags=["timm", None, "", "  ", "resnet18", "timm", " resnet18 "])
    assert tracker.tags == ["timm", "resnet18"]

    from mlfw.config import instantiate

    cfg_path = Path(__file__).resolve().parents[3] / "configs" / "recipes" / "clearml.yaml"
    config = load_config(cfg_path)
    catalog = load_builtin_packages(ComponentCatalog())
    built = instantiate(config.tracking["clearml"], catalog.lookup(Category.TRACKING))
    assert isinstance(built, ClearMLTracker)
    assert built.tags == [
        "smoke",
        "timm",
        "resnet18",
        "AdamW",
        "CosineAnnealingLR",
        "lr=0.0003",
        "bs=16",
        "epochs=2",
        "img=64x64",
    ]

    override_cfg = load_config(cfg_path, ["training.precision=32", "training.optimizer={_target_: Adam}"])
    override_tracker = instantiate(override_cfg.tracking["clearml"], catalog.lookup(Category.TRACKING))
    assert isinstance(override_tracker, ClearMLTracker)
    assert "32" in override_tracker.tags
    assert "lr=default" in override_tracker.tags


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


def test_clearml_validates_artifact_options_and_forwards_output_uri(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLTracker

    invalid_cases: tuple[dict[str, Any], ...] = (
        {"upload_exports": "yes"},
        {"upload_checkpoints": 1},
        {"output_uri": "   "},
        {"output_uri": 123},
    )
    for kwargs in invalid_cases:
        with pytest.raises(ConfigError):
            ClearMLTracker("colors", "trial", **kwargs)

    tracker = ClearMLTracker("colors", "trial", output_uri="s3://bucket/runs")
    tracker.start({"lr": 0.1})
    assert sdk.init.call_args.kwargs["output_uri"] == "s3://bucket/runs"
    tracker.finish(failed=False)


def test_clearml_log_artifact_respects_flags_sidecars_and_upload_failures(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLTracker

    task = sdk.init.return_value
    task.upload_artifact.return_value = True

    cfg = tmp_path / "config.yaml"
    ckpt = tmp_path / "best.ckpt"
    onnx_file = tmp_path / "model.onnx"
    sidecar = tmp_path / "model.onnx.data"
    for path in (cfg, ckpt, onnx_file, sidecar):
        path.write_text("x", encoding="utf-8")

    # Defaults: config + exports uploaded, checkpoints skipped.
    tracker = ClearMLTracker("colors", "trial")
    tracker.start({"lr": 0.1})
    tracker.log_artifact(cfg, kind="config")
    tracker.log_artifact(ckpt, kind="checkpoint")
    tracker.log_artifact(onnx_file, sidecars=(sidecar,), kind="export")
    task.connect_configuration.assert_called_once_with(cfg, name="config.yaml")
    assert task.upload_artifact.call_args_list == [
        call(name="config.yaml", artifact_object=cfg, wait_on_upload=True),
        call(name="model.onnx", artifact_object=onnx_file, wait_on_upload=True),
        call(name="model.onnx.data", artifact_object=sidecar, wait_on_upload=True),
    ]
    tracker.finish(failed=False)

    # Disabling upload_exports and enabling upload_checkpoints flips which files upload.
    task.reset_mock()
    sdk.current_task.return_value = None
    tracker2 = ClearMLTracker("colors", "trial", upload_exports=False, upload_checkpoints=True)
    tracker2.start({"lr": 0.1})
    tracker2.log_artifact(ckpt, kind="checkpoint")
    tracker2.log_artifact(onnx_file, sidecars=(sidecar,), kind="export")
    assert task.upload_artifact.call_args_list == [
        call(name="best.ckpt", artifact_object=ckpt, wait_on_upload=True),
    ]

    # Declined or raising uploads surface errors so TrackerLogger can isolate and mark the destination failed.
    task.upload_artifact.reset_mock()
    task.upload_artifact.return_value = False
    with pytest.raises(FrameworkError, match="declined upload"):
        tracker2.log_artifact(onnx_file, sidecars=(sidecar,), kind="config")
    assert task.upload_artifact.call_count == 1

    task.upload_artifact.reset_mock()
    task.upload_artifact.side_effect = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="network down"):
        tracker2.log_artifact(onnx_file, sidecars=(sidecar,), kind="config")
    assert task.upload_artifact.call_count == 1
    tracker2.finish(failed=True)


def test_run_experiment_uploads_config_manifest_and_exported_files_to_clearml(tmp_path: Path, sdk: Mock) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    task = sdk.init.return_value
    task.upload_artifact.return_value = True

    config = make_config(tmp_path)
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        dirpath=str(config.run.output_dir / "checkpoints"),
        filename="best",
        monitor="val/loss",
    )
    config.tracking["clearml"] = ComponentConfig(
        target="clearml",
        project_name="colors",
        task_name="export-run",
        upload_checkpoints=True,
    )
    config.export["onnx"] = ComponentConfig(target="onnx", opset=18, external_data=True)

    run_experiment(config)
    uploaded_names = [entry.kwargs["name"] for entry in task.upload_artifact.call_args_list]
    assert uploaded_names == ["config.yaml", "best.ckpt", "model.onnx", "model.onnx.data", "model.json"]
    # All artifact uploads must happen before finish() flushes and closes the task.
    call_names = [entry[0] for entry in task.method_calls]
    last_upload = max(idx for idx, name in enumerate(call_names) if name == "upload_artifact")
    first_flush = next(idx for idx, name in enumerate(call_names) if name == "flush")
    assert last_upload < first_flush


def test_run_experiment_isolates_artifact_upload_failure_and_keeps_local_exports(
    tmp_path: Path,
    sdk: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    task = sdk.init.return_value

    def fail_on_sidecar(*, name: str, artifact_object: Any, wait_on_upload: bool) -> bool:
        del artifact_object, wait_on_upload
        if name == "model.onnx.data":
            raise RuntimeError("storage quota exceeded")
        return True

    task.upload_artifact.side_effect = fail_on_sidecar

    config = make_config(tmp_path)
    config.tracking["clearml"] = ComponentConfig(
        target="clearml",
        project_name="colors",
        task_name="failing-upload",
    )
    config.export["onnx"] = ComponentConfig(target="onnx", opset=18, external_data=True)

    with caplog.at_level("WARNING", logger="mlfw.training.logger"):
        result = run_experiment(config)

    assert "onnx" in result.exported
    assert "storage quota exceeded" in caplog.text

    # Local export bundle must stay completely intact, while ClearML skips manifest upload and completes.
    export_dir = config.run.output_dir / "export"
    assert (export_dir / "model.onnx").is_file()
    assert (export_dir / "model.onnx.data").is_file()
    assert (export_dir / "model.json").is_file()

    uploaded_names = [entry.kwargs["name"] for entry in task.upload_artifact.call_args_list]
    assert "model.json" not in uploaded_names
    task.mark_failed.assert_not_called()
    task.mark_completed.assert_called_once()


def test_failed_config_upload_warns_without_silencing_metrics(
    tmp_path: Path,
    sdk: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    task = sdk.init.return_value

    def fail_on_config(*, name: str, artifact_object: Any, wait_on_upload: bool) -> bool:
        del artifact_object, wait_on_upload
        if name == "config.yaml":
            raise RuntimeError("config upload rejected")
        return True

    task.upload_artifact.side_effect = fail_on_config

    config = make_config(tmp_path)
    config.tracking["clearml"] = ComponentConfig(
        target="clearml",
        project_name="colors",
        task_name="config-upload-warn",
    )

    with caplog.at_level("WARNING", logger="mlfw.training.logger"):
        run_experiment(config)

    assert "config upload rejected" in caplog.text
    assert task.get_logger.return_value.report_scalar.call_count > 0
    task.mark_failed.assert_not_called()
    task.mark_completed.assert_called_once()


def test_log_html_configures_upload_destination_lazily_and_skips_offline(sdk: Mock) -> None:
    import io

    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "html-run", output_uri="s3://bucket/clearml")
    tracker.start({"training": {"epochs": 1}})
    logger = sdk.init.return_value.get_logger.return_value
    logger.set_default_upload_destination.assert_not_called()

    html = "<!doctype html><html><body>demo</body></html>"
    tracker.log_html("samples", "val", html, step=12)
    tracker.log_html("samples", "test", html, step=16)
    logger.set_default_upload_destination.assert_called_once_with("s3://bucket/clearml")
    assert logger.report_media.call_count == 2
    kwargs = logger.report_media.call_args_list[0].kwargs
    assert kwargs["title"] == "samples"
    assert kwargs["series"] == "val"
    assert kwargs["iteration"] == 12
    assert kwargs["file_extension"] == "html"
    assert isinstance(kwargs["stream"], io.StringIO)
    assert kwargs["stream"].getvalue() == html
    tracker.finish(failed=False)

    # Offline mode leaves ClearML's local session upload destination untouched.
    sdk.reset_mock()
    sdk.current_task.return_value = None
    sdk.is_offline.return_value = True
    offline_tracker = ClearMLTracker("colors", "offline-html", output_uri="s3://bucket/clearml")
    offline_tracker.start({"training": {"epochs": 1}})
    offline_tracker.log_html("samples", "val", html, step=0)
    offline_logger = sdk.init.return_value.get_logger.return_value
    offline_logger.set_default_upload_destination.assert_not_called()
    offline_logger.report_media.assert_called_once()
    offline_tracker.finish(failed=False)


def test_log_html_destination_failure_does_not_block_scalars(
    tmp_path: Path,
    sdk: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from lightning import LightningModule

    from mlfw.tracking import ClearMLTracker
    from mlfw.training.logger import TrackerLogger

    logger = sdk.init.return_value.get_logger.return_value
    logger.set_default_upload_destination.side_effect = FileExistsError("destination unavailable")

    tracker = ClearMLTracker("colors", "html-fail", output_uri="file:///bad/path")
    tracker.start({"training": {"epochs": 1}})
    pl_logger = TrackerLogger("clearml", tracker, LightningModule(), tmp_path)

    with caplog.at_level("WARNING", logger="mlfw.training.logger"):
        pl_logger.log_html("samples", "val", "<html></html>", step=1)
    assert "destination unavailable" in caplog.text

    pl_logger.log_metrics({"val/loss": 0.5}, step=2)
    logger.report_scalar.assert_called_once_with(title="loss", series="val", value=0.5, iteration=0)
    tracker.finish(failed=False)


def test_clearml_log_summary_skips_non_finite_and_isolates_errors(
    tmp_path: Path,
    sdk: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from lightning import LightningModule

    from mlfw.tracking import ClearMLTracker
    from mlfw.training.logger import TrackerLogger

    tracker = ClearMLTracker("colors", "summary-run")
    tracker.start({"training": {"epochs": 1}})
    logger = sdk.init.return_value.get_logger.return_value

    with caplog.at_level("WARNING", logger="mlfw.tracking.clearml"):
        tracker.log_summary({"loss": 0.123, "bad_nan": float("nan"), "bad_inf": float("inf"), "acc": 0.85})
    assert logger.report_single_value.call_args_list == [
        call(name="loss", value=0.123),
        call(name="acc", value=0.85),
    ]
    assert "bad_nan" in caplog.text
    assert "bad_inf" in caplog.text

    logger.report_single_value.side_effect = RuntimeError("single value denied")
    pl_logger = TrackerLogger("clearml", tracker, LightningModule(), tmp_path)
    with caplog.at_level("WARNING", logger="mlfw.training.logger"):
        pl_logger.log_summary({"loss": 0.5})
    assert "single value denied" in caplog.text
    assert pl_logger.error is None
    tracker.finish(failed=False)


def test_clearml_last_task_id_extra_params_and_mark_aborted(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLTracker

    tracker = ClearMLTracker("colors", "trial-1")
    assert tracker.last_task_id is None
    with pytest.raises(FrameworkError, match="Start the ClearML tracker"):
        tracker.log_extra_params("hpo", {"lr": 0.001})

    task = sdk.init.return_value
    tracker.start({"training": {"epochs": 2}})
    assert tracker.last_task_id == "task-id"

    with pytest.raises(ConfigError, match="section"):
        tracker.log_extra_params("   ", {"lr": 0.001})

    task.set_parameters_as_dict.reset_mock()
    tracker.log_extra_params("hpo", {"lr": 0.001, "variant": "adamw"})
    task.set_parameters_as_dict.assert_called_once_with({"hpo": {"lr": 0.001, "variant": "adamw"}})

    tracker.finish(failed=False)
    assert tracker.last_task_id == "task-id"
    task.mark_completed.assert_called_once_with(ignore_errors=False)

    # Aborted task logs tag, flushes, marks stopped (not completed/failed), and closes.
    sdk.reset_mock()
    sdk.current_task.return_value = None
    sdk.is_offline.return_value = False
    aborted_task = sdk.init.return_value
    aborted_task.id = "task-id-2"
    aborted_task.get_parameters.return_value = {"training/epochs": "2"}
    sdk.get_task.return_value.get_parameters.return_value = {"training/epochs": "2"}

    tracker.start({"training": {"epochs": 2}})
    assert tracker.last_task_id == "task-id-2"
    tracker.mark_aborted("pruned_at_epoch_2", tag="pruned")
    tracker.finish(failed=False)
    assert aborted_task.method_calls[-4:] == [
        call.add_tags(["pruned"]),
        call.flush(wait_for_uploads=True),
        call.close(),
        call.mark_stopped(force=True, status_message="pruned_at_epoch_2"),
    ]
    aborted_task.mark_completed.assert_not_called()
    aborted_task.mark_failed.assert_not_called()
    assert tracker.last_task_id == "task-id-2"

    # A second start resets aborted state so finish(failed=False) calls mark_completed.
    sdk.reset_mock()
    sdk.current_task.return_value = None
    sdk.is_offline.return_value = False
    third_task = sdk.init.return_value
    third_task.id = "task-id-3"
    third_task.get_parameters.return_value = {"training/epochs": "2"}
    sdk.get_task.return_value.get_parameters.return_value = {"training/epochs": "2"}

    tracker.start({"training": {"epochs": 2}})
    tracker.finish(failed=False)
    third_task.add_tags.assert_not_called()
    third_task.mark_stopped.assert_not_called()
    third_task.mark_completed.assert_called_once_with(ignore_errors=False)
    third_task.close.assert_called_once()


def test_clearml_closes_task_on_keyboard_interrupt_and_runtime_error(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLTracker

    for exc in (RuntimeError("CUDA out of memory"), KeyboardInterrupt()):
        sdk.reset_mock()
        sdk.current_task.return_value = None
        sdk.is_offline.return_value = False
        task = sdk.init.return_value
        task.id = "failing-task"
        task.get_parameters.return_value = {"a": "1"}
        sdk.get_task.return_value.get_parameters.return_value = {"a": "1"}
        tracker = ClearMLTracker("colors", "fail-trial")
        tracker.start({"a": 1})
        with pytest.raises(type(exc)):
            try:
                raise exc
            finally:
                tracker.finish(failed=True)
        task.flush.assert_called_once_with(wait_for_uploads=True)
        task.mark_failed.assert_called_once_with(ignore_errors=False)
        task.close.assert_called_once()
        assert tracker.last_task_id == "failing-task"


def test_clearml_hpo_summary_legacy_symbols_removed() -> None:
    from mlfw import tracking
    from mlfw.tracking import clearml as clearml_mod

    assert not hasattr(tracking, "publish_clearml_hpo_summary")
    assert not hasattr(clearml_mod, "publish_clearml_hpo_summary")
    assert not hasattr(clearml_mod, "_report_hpo_plots")
    assert not hasattr(clearml_mod, "_report_hpo_values_and_files")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"project_name": " "},
        {"study_name": ""},
        {"metric": "  "},
        {"direction": ""},
        {"output_uri": "   "},
        {"output_uri": 123},
    ],
)
def test_clearml_hpo_summary_validates_inputs(kwargs: dict[str, Any]) -> None:
    from mlfw.tracking import ClearMLHpoSummary

    base: dict[str, Any] = {
        "project_name": "colors",
        "study_name": "sweep-1",
        "metric": "val/acc",
        "direction": "maximize",
        "hpo_meta": {"sampler": "tpe"},
    }
    base.update(kwargs)
    with pytest.raises(ConfigError):
        ClearMLHpoSummary(**base)


def test_clearml_hpo_summary_open_create_update_and_finish_completed(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    created_task = sdk.create.return_value
    created_task.id = "summary-task-id"
    created_task.output_uri = None
    created_task.get_parameters.return_value = {
        "hpo/study_name": "sweep-1",
        "hpo/metric": "val/acc",
        "hpo/direction": "maximize",
        "General/seed": "42",
    }
    created_task.upload_artifact.return_value = True
    logger = created_task.get_logger.return_value

    best_cfg = tmp_path / "best_config.yaml"
    best_cfg.write_text("training:\n  optimizer:\n    lr: 0.001\n", encoding="utf-8")
    trials_csv = tmp_path / "trials.csv"
    trials_csv.write_text("number,state,value\n0,COMPLETE,0.5\n1,COMPLETE,0.8\n", encoding="utf-8")

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-1",
        metric="val/acc",
        direction="maximize",
        hpo_meta={
            "study_name": "ignored",
            "metric": "ignored",
            "direction": "ignored",
            "sampler": "tpe",
            "n_trials": 3,
        },
        output_uri="s3://bucket/hpo",
    )
    assert summary.is_offline is False
    assert summary.task_id is None

    task_id = summary.open()
    assert task_id == "summary-task-id"
    assert summary.task_id == "summary-task-id"
    assert summary.is_offline is False
    sdk.create.assert_called_once_with(
        project_name="colors",
        task_name="sweep-1-summary",
        task_type="optimizer",
        detect_repository=False,
        add_task_init_call=False,
        packages=False,
    )
    assert created_task.output_uri == "s3://bucket/hpo"
    created_task.add_tags.assert_called_once_with(["hpo", "study:sweep-1", "summary"])
    expected_hpo = {
        "study_name": "sweep-1",
        "metric": "val/acc",
        "direction": "maximize",
        "sampler": "tpe",
        "n_trials": 3,
    }
    created_task.set_parameters_as_dict.assert_called_once_with({"hpo": expected_hpo})
    created_task.mark_started.assert_called_once_with(force=True)
    sdk.init.assert_not_called()

    snapshot = ClearMLHpoSnapshot(
        trials_table=(
            ("number", "state", "value"),
            (0, "COMPLETE", 0.5),
            (1, "COMPLETE", 0.8),
        ),
        objective_history=[(0, 0.5, 0.5), (1, 0.8, 0.8)],
        best_params={"training.optimizer": "sgd", "training.optimizer.momentum": 0.9},
        best_objective=0.8,
        best_trial_number=1,
        counts={"complete": 2, "pruned": 1, "failed": 0},
        param_importances={"lr": 0.8, "bad": float("nan"), "bs": 0.2},
        best_config_path=best_cfg,
        trials_csv_path=trials_csv,
    )
    summary.update(snapshot)

    assert logger.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.5, iteration=0),
        call(title="objective", series="best", value=0.5, iteration=0),
        call(title="objective", series="trial", value=0.8, iteration=1),
        call(title="objective", series="best", value=0.8, iteration=1),
    ]
    table_kwargs = logger.report_table.call_args.kwargs
    assert table_kwargs["title"] == "trials"
    assert table_kwargs["series"] == "summary"
    assert table_kwargs["iteration"] == 0
    assert table_kwargs["table_plot"] == [
        ["number", "state", "value"],
        [0, "COMPLETE", 0.5],
        [1, "COMPLETE", 0.8],
    ]
    assert all(isinstance(row, list) for row in table_kwargs["table_plot"])
    logger.report_histogram.assert_called_once_with(
        title="param_importance",
        series="importance",
        iteration=0,
        values=[0.8, 0.2],
        xlabels=["lr", "bs"],
        xaxis="Parameter",
        yaxis="Importance",
    )
    assert logger.report_single_value.call_args_list == [
        call(name="best_objective", value=0.8),
        call(name="best_trial", value=1),
        call(name="n_complete", value=2),
        call(name="n_pruned", value=1),
        call(name="n_failed", value=0),
    ]
    created_task.set_parameters.assert_called_once_with(
        {
            "General/seed": "42",
            "hpo/study_name": "sweep-1",
            "hpo/metric": "val/acc",
            "hpo/direction": "maximize",
            "hpo/sampler": "tpe",
            "hpo/n_trials": 3,
            "best/training.optimizer": "sgd",
            "best/training.optimizer.momentum": 0.9,
        }
    )
    assert created_task.connect_configuration.call_args_list == [
        call(trials_csv, name="trials.csv"),
        call(best_cfg, name="best_config.yaml"),
    ]
    assert created_task.upload_artifact.call_args_list == [
        call(name="trials.csv", artifact_object=trials_csv, wait_on_upload=True),
        call(name="best_config.yaml", artifact_object=best_cfg, wait_on_upload=True),
    ]
    created_task.flush.assert_called_once_with(wait_for_uploads=True)

    created_task.method_calls.clear()
    assert summary.finish() == "summary-task-id"
    assert summary.finish() == "summary-task-id"
    assert created_task.method_calls == [
        call.flush(wait_for_uploads=True),
        call.close(),
        call.mark_completed(ignore_errors=False),
    ]


def test_clearml_hpo_summary_replaces_best_params_on_choice_branch_switch(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    task = sdk.create.return_value
    task.id = "switch-task"
    task.upload_artifact.return_value = True

    stored_params: dict[str, Any] = {"General/note": "keep-me"}
    task.get_parameters.side_effect = lambda: dict(stored_params)

    def _replace_params(new_params: dict[str, Any]) -> None:
        stored_params.clear()
        stored_params.update(new_params)

    task.set_parameters.side_effect = _replace_params

    best_cfg = tmp_path / "best_config.yaml"
    best_cfg.write_text("lr: 0.001\n", encoding="utf-8")
    trials_csv = tmp_path / "trials.csv"
    trials_csv.write_text("number,value\n0,0.5\n", encoding="utf-8")

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-switch",
        metric="val/loss",
        direction="minimize",
        hpo_meta={"sampler": "tpe", "nested": {"tags": ["a", "b"], "empty": {}, "opt": None}},
    )
    summary.open()
    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.5, 0.5)],
            best_params={
                "training.optimizer": "sgd",
                "training.optimizer.momentum": 0.9,
                "nested": {"alpha": 0.1, "off": None},
            },
            best_objective=0.5,
            best_trial_number=0,
            counts={"complete": 1, "pruned": 0, "failed": 0},
            best_config_path=best_cfg,
            trials_csv_path=trials_csv,
        )
    )
    assert stored_params["best/training.optimizer"] == "sgd"
    assert stored_params["best/training.optimizer.momentum"] == 0.9
    assert stored_params["best/nested/alpha"] == 0.1
    assert stored_params["best/nested/off"] == ""
    assert stored_params["General/note"] == "keep-me"
    assert stored_params["hpo/nested/tags"] == '["a", "b"]'
    assert stored_params["hpo/nested/empty"] == "{}"
    assert stored_params["hpo/nested/opt"] == ""

    # Choice branch switches from sgd to adamw: momentum must disappear; trials.csv re-uploads; best_config skips.
    task.connect_configuration.reset_mock()
    task.upload_artifact.reset_mock()
    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.5, 0.5), (1, 0.4, 0.4)],
            best_params={"training.optimizer": "adamw", "training.optimizer.weight_decay": 0.01},
            best_objective=0.4,
            best_trial_number=0,
            counts={"complete": 2, "pruned": 0, "failed": 0},
            best_config_path=best_cfg,
            trials_csv_path=trials_csv,
        )
    )
    assert "best/training.optimizer.momentum" not in stored_params
    assert "best/nested/alpha" not in stored_params
    assert stored_params["best/training.optimizer"] == "adamw"
    assert stored_params["best/training.optimizer.weight_decay"] == 0.01
    assert stored_params["General/note"] == "keep-me"
    assert stored_params["hpo/study_name"] == "sweep-switch"
    assert task.upload_artifact.call_args_list == [
        call(name="trials.csv", artifact_object=trials_csv, wait_on_upload=True),
    ]

    # When best_trial_number changes, best_config.yaml uploads again.
    task.upload_artifact.reset_mock()
    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.5, 0.5), (1, 0.4, 0.4)],
            best_params={"training.optimizer": "adamw"},
            best_objective=0.4,
            best_trial_number=1,
            counts={"complete": 2, "pruned": 0, "failed": 0},
            best_config_path=best_cfg,
            trials_csv_path=trials_csv,
        )
    )
    assert task.upload_artifact.call_args_list == [
        call(name="trials.csv", artifact_object=trials_csv, wait_on_upload=True),
        call(name="best_config.yaml", artifact_object=best_cfg, wait_on_upload=True),
    ]


def test_clearml_hpo_summary_flush_failure_does_not_advance_cursors(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    task = sdk.create.return_value
    task.id = "retry-task"
    task.get_parameters.return_value = {}
    task.upload_artifact.return_value = True
    logger = task.get_logger.return_value

    best_cfg = tmp_path / "best_config.yaml"
    best_cfg.write_text("lr: 0.001\n", encoding="utf-8")

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-retry",
        metric="val/loss",
        direction="minimize",
        hpo_meta={},
    )
    summary.open()

    snap = ClearMLHpoSnapshot(
        trials_table=[],
        objective_history=[(0, 0.5, 0.5), (1, 0.4, 0.4)],
        best_params={"lr": 0.001},
        best_objective=0.4,
        best_trial_number=1,
        counts={"complete": 2, "pruned": 0, "failed": 0},
        best_config_path=best_cfg,
    )

    task.flush.side_effect = RuntimeError("transient network error")
    with pytest.raises(RuntimeError, match="transient network error"):
        summary.update(snap)

    # Second update after flush recovers must re-report trials 0 & 1 and re-upload best_config.yaml.
    logger.report_scalar.reset_mock()
    task.upload_artifact.reset_mock()
    task.flush.side_effect = None
    summary.update(snap)

    assert logger.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.5, iteration=0),
        call(title="objective", series="best", value=0.5, iteration=0),
        call(title="objective", series="trial", value=0.4, iteration=1),
        call(title="objective", series="best", value=0.4, iteration=1),
    ]
    assert task.upload_artifact.call_args_list == [
        call(name="best_config.yaml", artifact_object=best_cfg, wait_on_upload=True),
    ]

    # Third update with same history skips already-committed trials and best_config.yaml.
    logger.report_scalar.reset_mock()
    task.upload_artifact.reset_mock()
    summary.update(snap)
    logger.report_scalar.assert_not_called()
    task.upload_artifact.assert_not_called()


def test_clearml_hpo_summary_reuses_existing_task_and_skips_reported_trials(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    existing = sdk.get_task.return_value
    existing.id = "existing-id"
    existing.get_archived.return_value = False
    existing.get_reported_scalars.return_value = {"objective": {"trial": {"x": [0.0, 1.0]}}}
    existing.get_parameters.return_value = {}
    existing.upload_artifact.return_value = True
    logger = existing.get_logger.return_value

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-resume",
        metric="val/loss",
        direction="minimize",
        hpo_meta={},
    )
    assert summary.open(existing_task_id="existing-id") == "existing-id"
    sdk.create.assert_not_called()
    existing.mark_started.assert_called_once_with(force=True)

    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.5, 0.5), (1, 0.4, 0.4), (2, 0.3, 0.3)],
            best_params={"lr": 0.001},
            best_objective=0.3,
            best_trial_number=2,
            counts={"complete": 3, "pruned": 0, "failed": 0},
        )
    )
    assert logger.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.3, iteration=2),
        call(title="objective", series="best", value=0.3, iteration=2),
    ]


def test_clearml_hpo_summary_falls_back_on_archived_or_missing_task(
    sdk: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    archived = Mock(id="old-archived")
    archived.get_archived.return_value = True

    created = sdk.create.return_value
    created.id = "fresh-id"
    created.get_parameters.return_value = {}
    created.upload_artifact.return_value = True

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-fallback",
        metric="val/loss",
        direction="minimize",
        hpo_meta={},
    )

    # Case 1: archived task triggers warning + fallback Task.create + reset _reported_trials.
    sdk.get_task.return_value = archived
    with caplog.at_level("WARNING", logger="mlfw.tracking.clearml"):
        assert summary.open(existing_task_id="old-archived") == "fresh-id"
    assert "old-archived" in caplog.text
    assert "archived" in caplog.text
    sdk.create.assert_called_once()
    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.9, 0.9)],
            best_params=None,
            best_objective=0.9,
            best_trial_number=0,
            counts={"complete": 1, "pruned": 0, "failed": 0},
        )
    )
    assert created.get_logger.return_value.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.9, iteration=0),
        call(title="objective", series="best", value=0.9, iteration=0),
    ]

    # Case 2: get_task raises triggers warning + fallback Task.create + resets _reported_trials.
    sdk.create.reset_mock()
    created.get_logger.return_value.report_scalar.reset_mock()
    created.id = "fresh-id-2"
    caplog.clear()
    sdk.get_task.side_effect = RuntimeError("task deleted")
    with caplog.at_level("WARNING", logger="mlfw.tracking.clearml"):
        assert summary.open(existing_task_id="deleted-id") == "fresh-id-2"
    assert "deleted-id" in caplog.text
    sdk.create.assert_called_once()
    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[],
            objective_history=[(0, 0.9, 0.9)],
            best_params=None,
            best_objective=0.9,
            best_trial_number=0,
            counts={"complete": 1, "pruned": 0, "failed": 0},
        )
    )
    assert created.get_logger.return_value.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.9, iteration=0),
        call(title="objective", series="best", value=0.9, iteration=0),
    ]


def test_clearml_hpo_summary_finish_status_order_and_idempotency(sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"

    cases: list[tuple[bool, str | None, Any]] = [
        (False, None, call.mark_completed(ignore_errors=False)),
        (False, "stopped early", call.mark_stopped(force=True, status_message="stopped early")),
        (True, None, call.mark_failed(ignore_errors=False)),
        (True, "ignored", call.mark_failed(ignore_errors=False)),
    ]
    for idx, (failed, aborted_reason, expected_status) in enumerate(cases):
        task = Mock(id=f"task-{idx}")
        sdk.create.return_value = task
        summary = ClearMLHpoSummary(
            project_name="colors",
            study_name=f"study-{idx}",
            metric="val/loss",
            direction="minimize",
            hpo_meta={},
        )
        assert summary.open() == f"task-{idx}"
        task.method_calls.clear()
        assert summary.finish(failed=failed, aborted_reason=aborted_reason) == f"task-{idx}"
        assert summary.finish(failed=failed, aborted_reason=aborted_reason) == f"task-{idx}"
        assert task.method_calls == [
            call.flush(wait_for_uploads=True),
            call.close(),
            expected_status,
        ]


def test_clearml_hpo_summary_offline_mode_defers_to_finish(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    sdk.is_offline.return_value = True
    offline_task = sdk.init.return_value
    offline_task.id = "offline-summary-id"
    offline_task.get_parameters.return_value = {}
    offline_task.upload_artifact.return_value = True
    logger = offline_task.get_logger.return_value

    trials_csv = tmp_path / "trials.csv"
    trials_csv.write_text("number,value\n0,0.5\n", encoding="utf-8")

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-offline",
        metric="val/loss",
        direction="minimize",
        hpo_meta={"sampler": "tpe"},
        output_uri="s3://bucket/hpo",
    )
    assert summary.open() is None
    assert summary.is_offline is True
    assert summary.task_id is None
    sdk.create.assert_not_called()
    sdk.init.assert_not_called()

    # Empty offline finish without any snapshot is a no-op.
    assert summary.finish() is None
    sdk.init.assert_not_called()

    summary.update(
        ClearMLHpoSnapshot(
            trials_table=[["number", "value"], [0, 0.5]],
            objective_history=[(0, 0.5, 0.5)],
            best_params={"lr": 0.01},
            best_objective=0.5,
            best_trial_number=0,
            counts={"complete": 1, "pruned": 0, "failed": 0},
        )
    )
    latest = ClearMLHpoSnapshot(
        trials_table=[["number", "value"], [0, 0.5], [1, 0.3]],
        objective_history=[(0, 0.5, 0.5), (1, 0.3, 0.3)],
        best_params={"lr": 0.001},
        best_objective=0.3,
        best_trial_number=1,
        counts={"complete": 2, "pruned": 0, "failed": 0},
        trials_csv_path=trials_csv,
    )
    summary.update(latest)
    sdk.init.assert_not_called()

    # Refuse offline finish if another ClearML task is active.
    sdk.current_task.return_value = Mock(id="other")
    with pytest.raises(ConfigError, match="active task"):
        summary.finish()
    sdk.init.assert_not_called()

    sdk.current_task.return_value = None
    assert summary.finish(aborted_reason="user interrupted") == "offline-summary-id"
    assert summary.task_id == "offline-summary-id"
    sdk.set_random_seed.assert_called_once_with(None)
    sdk.init.assert_called_once_with(
        project_name="colors",
        task_name="sweep-offline-summary",
        task_type="optimizer",
        tags=["hpo", "study:sweep-offline", "summary"],
        reuse_last_task_id=False,
        auto_connect_frameworks=False,
        auto_connect_arg_parser=False,
        auto_resource_monitoring=False,
        auto_connect_streams=True,
        output_uri="s3://bucket/hpo",
    )
    assert logger.report_scalar.call_args_list == [
        call(title="objective", series="trial", value=0.5, iteration=0),
        call(title="objective", series="best", value=0.5, iteration=0),
        call(title="objective", series="trial", value=0.3, iteration=1),
        call(title="objective", series="best", value=0.3, iteration=1),
    ]
    offline_task.upload_artifact.assert_called_once_with(
        name="trials.csv",
        artifact_object=trials_csv,
        wait_on_upload=True,
    )
    assert offline_task.method_calls[-3:] == [
        call.flush(wait_for_uploads=True),
        call.close(),
        call.mark_stopped(force=True, status_message="user interrupted"),
    ]
    # Second finish() is a no-op.
    assert summary.finish() == "offline-summary-id"
    sdk.init.assert_called_once()


def test_clearml_hpo_summary_skips_non_finite_and_raises_on_declined_upload(tmp_path: Path, sdk: Mock) -> None:
    from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary

    sdk.TaskTypes.optimizer = "optimizer"
    task = sdk.create.return_value
    task.id = "edge-task"
    task.get_parameters.return_value = {}
    task.upload_artifact.return_value = False
    logger = task.get_logger.return_value

    trials_csv = tmp_path / "trials.csv"
    trials_csv.write_text("number,value\n0,0.5\n", encoding="utf-8")

    summary = ClearMLHpoSummary(
        project_name="colors",
        study_name="sweep-edge",
        metric="val/loss",
        direction="minimize",
        hpo_meta={},
    )
    summary.open()
    with pytest.raises(FrameworkError, match="declined upload"):
        summary.update(
            ClearMLHpoSnapshot(
                trials_table=[],
                objective_history=[(0, float("nan"), float("inf"))],
                best_params=None,
                best_objective=float("nan"),
                best_trial_number=None,
                counts={"complete": 0, "pruned": 0, "failed": 1},
                param_importances={"lr": float("nan")},
                trials_csv_path=trials_csv,
            )
        )
    logger.report_scalar.assert_not_called()
    logger.report_histogram.assert_not_called()
    assert logger.report_single_value.call_args_list == [
        call(name="n_complete", value=0),
        call(name="n_pruned", value=0),
        call(name="n_failed", value=1),
    ]
