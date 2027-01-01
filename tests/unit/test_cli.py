"""Unit tests for the `mlfw` Typer CLI with explicit ComponentCatalog DI."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from mlfw.cli import app, create_app
from mlfw.core import ComponentCatalog

runner = CliRunner()
CLASSIFICATION = Path(__file__).resolve().parents[2] / "configs" / "classification.yaml"


class _SampleAdamW:
    """Decoupled weight decay Adam optimizer."""

    def __init__(self, lr: float = 3e-4, weight_decay: float = 0.01) -> None:
        self.lr = lr
        self.weight_decay = weight_decay


class _FlexibleComponent:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


@pytest.fixture
def isolated_cli() -> typer.Typer:
    catalog = ComponentCatalog()
    for category, name in (
        ("sources", "table"),
        ("splits", "random"),
        ("inputs", "image"),
        ("models", "timm"),
        ("tasks", "classification"),
    ):
        catalog.registry(category).register(name)(_FlexibleComponent)
    catalog.registry("targets").register("label")(_FlexibleComponent)
    catalog.registry("transforms", fallback_modules=("albumentations",)).register("albumentations")(_FlexibleComponent)
    reg = catalog.registry("optimizers", fallback_modules=("torch.optim",), injected_params=("params",))
    reg.register("adamw")(_SampleAdamW)
    return create_app(catalog)


def test_cli_validate_accepts_valid_config_with_overrides(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
) -> None:
    exp_path = write_yaml(
        "exp.yaml",
        """
run: { name: cli-validate }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    res = runner.invoke(isolated_cli, ["validate", str(exp_path), "training.max_epochs=7"])
    assert res.exit_code == 0
    assert "_target_: AdamW" in res.stdout
    assert "max_epochs: 7" in res.stdout


def test_cli_validate_rejects_invalid_schema(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
) -> None:
    bad_path = write_yaml("bad.yaml", "unknown: true\n")
    res = runner.invoke(isolated_cli, ["validate", str(bad_path)])
    assert res.exit_code == 1
    assert "Config error:" in res.stdout


@pytest.mark.parametrize(
    "override",
    [
        "training.precision=16-true",
        "training.max_epoch=7",
        "data.loader.num_worker=2",
        "training.optimizer.params=[]",
        "training.scheduler.optimizer=AdamW",
        "tasks.label.target_encoder.name=other",
        "tasks.label.target_info=other",
    ],
)
def test_validate_reports_invalid_option_before_loading_data(override: str) -> None:
    result = runner.invoke(app, ["validate", str(CLASSIFICATION), "data.source.path=missing.csv", override])
    assert result.exit_code == 1
    assert override.partition("=")[0] in result.stdout


def test_validate_accepts_native_options_without_reading_data() -> None:
    overrides = [
        "data.source.path=missing.csv",
        "training.limit_train_batches=1",
        "data.loader.persistent_workers=true",
    ]
    result = runner.invoke(app, ["validate", str(CLASSIFICATION), *overrides])
    assert result.exit_code == 0
    assert "signatures" in result.stdout


def test_cli_validate_rejects_invalid_component_parameters(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
) -> None:
    bad_component_path = write_yaml(
        "bad_component.yaml",
        """
run: { name: bad-component }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
transforms:
  train:
    _target_: albumentations
    steps:
      - _target_: Resize
        bad_height_param: 224
        width: 224
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
    loss: { _target_: NotALoss }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    res = runner.invoke(isolated_cli, ["validate", str(bad_component_path)])
    assert res.exit_code == 1
    assert "[transforms.train.steps[0]]" in res.stdout
    assert "Resize" in res.stdout
    assert "height" in res.stdout


def test_cli_list_shows_registered_and_fallback_namespaces(isolated_cli: typer.Typer) -> None:
    res = runner.invoke(isolated_cli, ["list", "optimizers"])
    assert res.exit_code == 0
    assert "adamw" in res.stdout
    assert "torch.optim.*" in res.stdout


@pytest.mark.parametrize(
    ("name", "expected_param"),
    [
        ("adamw", "weight_decay"),
        ("RMSprop", "alpha"),
    ],
)
def test_cli_inspect_shows_parameters(isolated_cli: typer.Typer, name: str, expected_param: str) -> None:
    res = runner.invoke(isolated_cli, ["inspect", "optimizers", name])
    assert res.exit_code == 0
    assert expected_param in res.stdout


def test_cli_inspect_rejects_unknown_component(isolated_cli: typer.Typer) -> None:
    res = runner.invoke(isolated_cli, ["inspect", "optimizers", "NoSuchOptim"])
    assert res.exit_code == 1
    assert "Registry error:" in res.stdout


def test_cli_inspect_native_albumentations_transform() -> None:
    res = runner.invoke(app, ["inspect", "transforms", "ColorJitter"])
    assert res.exit_code == 0
    assert "brightness_range" in res.stdout


@pytest.mark.parametrize(
    ("category", "component", "parameter", "source"),
    [
        ("targets", "label", "name", "<framework>"),
        ("optimizers", "SGD", "params", "<framework>"),
        ("schedulers", "OneCycleLR", "max_lr", "<from optimizer>"),
        ("schedulers", "OneCycleLR", "total_steps", "<from training>"),
        ("schedulers", "CosineAnnealingLR", "T_max", "<from training>"),
        ("schedulers", "warmup_cosine", "T_max", "<from training>"),
        ("schedulers", "CyclicLR", "max_lr", "<required>"),
        ("metrics", "MulticlassAccuracy", "num_classes", "<from task>"),
        ("heads", "linear", "in_features", "<inferred>"),
        ("tasks", "classification", "weight", "1.0"),
    ],
)
def test_inspect_distinguishes_framework_arguments_from_user_options(
    category: str, component: str, parameter: str, source: str
) -> None:
    result = runner.invoke(app, ["inspect", category, component], env={"COLUMNS": "140"})
    assert result.exit_code == 0
    row = next(line for line in result.stdout.splitlines() if line.startswith(f"│ {parameter} "))
    assert source in row


def test_inspect_warmup_cosine_explains_warmup_choice() -> None:
    result = runner.invoke(app, ["inspect", "schedulers", "warmup_cosine"], env={"COLUMNS": "140"})
    assert result.exit_code == 0
    assert "warmup_iters" in result.stdout
    assert "warmup_ratio" in result.stdout
    assert "choose warmup_iters or warmup_ratio" in result.stdout


def test_inspect_preserves_metric_choices_and_optional_types() -> None:
    result = runner.invoke(app, ["inspect", "metrics", "MulticlassAccuracy"], env={"COLUMNS": "160"})
    assert result.exit_code == 0
    assert "'weighted'" in result.stdout
    assert "'samplewise'" in result.stdout
    assert "int | None" in result.stdout


def test_cli_schema_writes_json_file(isolated_cli: typer.Typer, tmp_path: Path) -> None:
    out_file = tmp_path / "schema.json"
    res = runner.invoke(isolated_cli, ["schema", "--output", str(out_file)])
    assert res.exit_code == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert "tasks" in written["properties"]
    assert "training" in written["properties"]
    description = written["$defs"]["TaskConfig"]["properties"]["lr"]["description"]
    assert "per-task learning rate" in description.lower()
    assert "training.optimizer.lr" in description


def test_cli_export_fails_cleanly_without_targets_or_config(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    missing_args = [
        "export",
        "--checkpoint",
        str(tmp_path / "best.ckpt"),
        "--config",
        str(tmp_path / "missing.yaml"),
    ]
    res = runner.invoke(isolated_cli, missing_args)
    assert res.exit_code == 1
    assert "Config error:" in res.output

    no_export_cfg = write_yaml(
        "no_export.yaml",
        """
run: { name: no-export }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    res_no_targets = runner.invoke(
        isolated_cli,
        ["export", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(no_export_cfg)],
    )
    assert res_no_targets.exit_code == 1
    assert "No export targets configured" in res_no_targets.output


def test_cli_list_and_inspect_export_and_task_modes() -> None:
    listed = runner.invoke(app, ["list", "export"])
    assert listed.exit_code == 0
    for backend in ("onnx", "pt2", "mnn"):
        assert backend in listed.stdout
    assert "torchscript" not in listed.stdout

    inspected_onnx = runner.invoke(app, ["inspect", "export", "onnx"], env={"COLUMNS": "140"})
    assert inspected_onnx.exit_code == 0
    assert "opset" in inspected_onnx.stdout
    assert "external_data" in inspected_onnx.stdout

    inspected_task = runner.invoke(app, ["inspect", "tasks", "classification"], env={"COLUMNS": "140"})
    assert inspected_task.exit_code == 0
    assert "Export modes:" in inspected_task.stdout
    assert "softmax (default), raw" in inspected_task.stdout


def test_cli_export_prints_export_table(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlfw.export import ArtifactRecord, ExportManifest, InputRecord, OutputRecord
    from mlfw.export.verify import Parity

    manifest = ExportManifest(
        inputs=(InputRecord(name="image", shape=(3, 16, 16), dtype="float32"),),
        outputs=(OutputRecord(name="y", mode="softmax", shape=(2,), dtype="float32"),),
        artifacts=(
            ArtifactRecord(
                name="onnx",
                file="model.onnx",
                sidecars=(),
                exporter="OnnxExporter",
                metadata={},
                parity=Parity(batches=(2, 1), max_diff=1e-6, allowance_used=0.01, atol=1e-4, rtol=1e-3),
            ),
        ),
    )
    exp_path = write_yaml(
        "export_ok.yaml",
        """
run: { name: export-ok }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    monkeypatch.setattr("mlfw.cli.export_checkpoint", lambda *args, **kwargs: manifest)
    res = runner.invoke(
        isolated_cli,
        ["export", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(exp_path)],
    )
    assert res.exit_code == 0, res.output
    assert "Exported" in res.output
    assert "Tol. used" in res.output
    assert "model.onnx" in res.output


def test_cli_test_fails_cleanly_on_missing_checkpoint_or_config(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    missing_cfg = runner.invoke(
        isolated_cli,
        ["test", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(tmp_path / "missing.yaml")],
    )
    assert missing_cfg.exit_code == 1
    assert "Config error:" in missing_cfg.output

    cfg = write_yaml(
        "test_cfg.yaml",
        """
run: { name: test-cfg }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    missing_ckpt = runner.invoke(
        isolated_cli,
        ["test", "--checkpoint", str(tmp_path / "missing.ckpt"), "--config", str(cfg)],
    )
    assert missing_ckpt.exit_code == 1
    assert "Config error:" in missing_ckpt.output


def test_cli_test_prints_sorted_metrics_table(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exp_path = write_yaml(
        "test_ok.yaml",
        """
run: { name: test-ok }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    from mlfw.core import EvaluationResult

    monkeypatch.setattr(
        "mlfw.cli.evaluate_checkpoint",
        lambda config, checkpoint, catalog=None: EvaluationResult(
            metrics={"test/loss": 0.25, "test/y/acc": 0.9},
        ),
    )
    res = runner.invoke(
        isolated_cli,
        ["test", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(exp_path)],
    )
    assert res.exit_code == 0, res.output
    assert "Test Metrics" in res.output
    assert "test/loss" in res.output
    assert "0.250000" in res.output
    assert "test/y/acc" in res.output
    assert "0.900000" in res.output
    assert res.output.index("test/loss") < res.output.index("test/y/acc")


def test_cli_train_does_not_duplicate_logged_runtime_or_interrupt_errors(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlfw.pipeline import log_exception

    exp_path = write_yaml(
        "train_fail.yaml",
        """
run: { name: train-fail }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )

    def fail_runtime(config: object, catalog: object = None) -> None:
        del config, catalog
        import logging

        exc = RuntimeError("already logged boom")
        log_exception(logging.getLogger("mlfw.test"), exc)
        raise exc

    def fail_interrupt(config: object, catalog: object = None) -> None:
        del config, catalog
        import logging

        exc = KeyboardInterrupt()
        log_exception(logging.getLogger("mlfw.test"), exc)
        raise exc

    monkeypatch.setattr("mlfw.cli.run_experiment", fail_runtime)
    res_err = runner.invoke(isolated_cli, ["train", str(exp_path)])
    assert res_err.exit_code == 1
    assert res_err.exception is None or isinstance(res_err.exception, SystemExit)

    monkeypatch.setattr("mlfw.cli.run_experiment", fail_interrupt)
    res_int = runner.invoke(isolated_cli, ["train", str(exp_path)])
    assert res_int.exit_code == 130
    assert res_int.output.strip() == ""


def test_cli_test_preserves_bracket_markup_in_metric_names(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    exp_path = write_yaml(
        "test_brackets.yaml",
        """
run: { name: test-brackets }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    from mlfw.core import EvaluationResult

    monkeypatch.setattr(
        "mlfw.cli.evaluate_checkpoint",
        lambda config, checkpoint, catalog=None: EvaluationResult(
            metrics={
                "test/source/clinic[test]/y/acc": 0.9,
                "test/source/clinic[/]/y/acc": 0.8,
            },
        ),
    )
    res = runner.invoke(
        isolated_cli,
        ["test", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(exp_path)],
    )
    assert res.exit_code == 0, res.output
    assert "clinic[test]" in res.output
    assert "clinic[/]" in res.output


def test_cli_test_separates_headline_and_test_by_source_tables(
    isolated_cli: typer.Typer,
    write_yaml: Callable[[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from mlfw.core import EvaluationResult

    exp_path = write_yaml(
        "test_by_source.yaml",
        """
run: { name: test-by-source }
data:
  source: { _target_: table, path: train.csv }
  split: { _target_: random }
  inputs: { image: { _target_: image, column: path } }
model: { _target_: timm, name: resnet18 }
tasks:
  y:
    _target_: classification
    target_encoder: { _target_: label, column: label, classes: [cat, dog] }
training:
  optimizer: { _target_: AdamW, lr: 0.001 }
""",
    )
    monkeypatch.setattr(
        "mlfw.cli.evaluate_checkpoint",
        lambda config, checkpoint, catalog=None: EvaluationResult(
            metrics={"test/y/acc": 0.9},
            by_source={"clinic": {"test/y/acc": 0.85}},
        ),
    )
    res = runner.invoke(
        isolated_cli,
        ["test", "--checkpoint", str(tmp_path / "best.ckpt"), "--config", str(exp_path)],
    )
    assert res.exit_code == 0, res.output
    assert "Test Metrics" in res.output
    assert "Test by source" in res.output
    assert res.output.index("Test Metrics") < res.output.index("Test by source")
    assert "clinic" in res.output
    assert "0.8500" in res.output
    assert "test/y/acc" in res.output
    assert "test/source/" not in res.output


def test_cli_hpo_validate_only_and_summary_table(
    isolated_cli: typer.Typer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlfw.hpo import HpoResult

    base_path = tmp_path / "base.yaml"
    base_path.write_text("run: { name: base }\n", encoding="utf-8")
    hpo_path = tmp_path / "hpo.yaml"
    hpo_path.write_text(
        f"""
name: demo-study
base_config: {base_path.name}
objective:
  metric: val/loss
  direction: minimize
n_trials: 5
search_space:
  training.optimizer.lr:
    type: float
    low: 1.0e-4
    high: 1.0e-2
    log: true
""",
        encoding="utf-8",
    )

    calls: list[tuple[str, object]] = []

    def fake_validate(config: object, *, catalog: object = None) -> None:
        del catalog
        calls.append(("validate", config))

    study_dir = tmp_path / "study"
    best_config_path = study_dir / "best_config.yaml"
    trials_csv = study_dir / "trials.csv"
    summary_result = HpoResult(
        study_dir=study_dir,
        study_db=study_dir / "study.db",
        trials_csv=trials_csv,
        best_config_path=best_config_path,
        best_trial_number=3,
        best_value=0.912345,
        counts={"complete": 4, "pruned": 1, "failed": 2},
        trials=[],
        summary_task_id="clearml-sum-42",
    )

    def fake_run(config: object, *, catalog: object = None) -> HpoResult:
        del catalog
        calls.append(("run", config))
        return summary_result

    monkeypatch.setattr("mlfw.cli.validate_hpo", fake_validate)
    monkeypatch.setattr("mlfw.cli.run_hpo", fake_run)

    res_validate = runner.invoke(
        isolated_cli,
        ["hpo", str(hpo_path), "--validate-only"],
        env={"COLUMNS": "240"},
    )
    assert res_validate.exit_code == 0, res_validate.output
    assert [name for name, _ in calls] == ["validate"]
    assert "valid" in res_validate.output.lower()
    assert "demo-study" in res_validate.output

    calls.clear()
    res_run = runner.invoke(isolated_cli, ["hpo", str(hpo_path)], env={"COLUMNS": "240"})
    assert res_run.exit_code == 0, res_run.output
    assert [name for name, _ in calls] == ["run"]
    assert "3" in res_run.output
    assert "0.912345" in res_run.output
    assert "4 complete" in res_run.output
    assert "1 pruned" in res_run.output
    assert "2 failed" in res_run.output
    assert str(best_config_path) in res_run.output
    assert str(trials_csv) in res_run.output
    assert "clearml-sum-42" in res_run.output

    no_summary_result = HpoResult(
        study_dir=study_dir,
        study_db=study_dir / "study.db",
        trials_csv=trials_csv,
        best_config_path=best_config_path,
        best_trial_number=3,
        best_value=0.912345,
        counts={"complete": 4, "pruned": 1, "failed": 2},
        trials=[],
        summary_task_id=None,
    )
    monkeypatch.setattr("mlfw.cli.run_hpo", lambda config, *, catalog=None: no_summary_result)
    res_no_summary = runner.invoke(isolated_cli, ["hpo", str(hpo_path)], env={"COLUMNS": "240"})
    assert res_no_summary.exit_code == 0, res_no_summary.output
    assert "ClearML summary" not in res_no_summary.output
