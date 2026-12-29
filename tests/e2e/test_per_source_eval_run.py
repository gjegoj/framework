"""End-to-end tests for automatic per-source test evaluation, ClearML routing, and SampleGrid source metadata."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from e2e.conftest import HtmlRecordingTracker, extract_html_payload
from mlfw.cli import create_app
from mlfw.config import load_config
from mlfw.core import Category, ComponentCatalog, SummaryTracker
from mlfw.pipeline import evaluate_checkpoint, load_builtin_packages, run_experiment

pytestmark = pytest.mark.e2e


class _FullRecordingTracker(HtmlRecordingTracker, SummaryTracker):
    def __init__(self) -> None:
        super().__init__()
        self.scalars: list[tuple[str, float, int, tuple[str, str] | None]] = []
        self.summaries: list[dict[str, float]] = []

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        self.scalars.append((key, value, step, class_series))

    def log_summary(self, metrics: Mapping[str, float]) -> None:
        self.summaries.append(dict(metrics))


def _build_per_source_config(base_path: Path, write_yaml: Callable[[str, str], Path], tmp_path: Path) -> Path:
    raw = yaml.safe_load(base_path.read_text())
    manifest_path = Path(raw["data"]["source"]["path"])
    manifest = pd.read_csv(manifest_path)

    mask = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    manifest["mask"] = "mask.png"
    manifest["age"] = [float(idx + 1) for idx in range(len(manifest))]
    manifest["_source"] = ["clinic" if idx % 2 == 0 else "web" for idx in range(len(manifest))]
    manifest.to_csv(manifest_path, index=False)

    for transform in raw["transforms"].values():
        transform["steps"].insert(0, {"_target_": "Resize", "height": 16, "width": 16})
    raw["model"] = {"_target_": "smp", "arch": "unet", "encoder_name": "resnet18", "encoder_weights": None}
    raw["tasks"]["mask"] = {
        "_target_": "segmentation",
        "weight": 0.5,
        "target_encoder": {"_target_": "mask", "column": "mask", "root_dir": str(tmp_path), "classes": ["bg", "pet"]},
        "metrics": {
            "iou": {"_target_": "MulticlassJaccardIndex", "average": "macro"},
            "per_class_iou": {"_target_": "MulticlassJaccardIndex", "average": "none"},
            "confusion": {"_target_": "MulticlassConfusionMatrix"},
        },
    }
    raw["tasks"]["age"] = {
        "_target_": "regression",
        "weight": 0.5,
        "target_encoder": {"_target_": "continuous", "column": "age"},
        "metrics": {"mae": {"_target_": "MeanAbsoluteError"}},
    }
    raw["tracking"] = {"team": {"_target_": "record_all"}}
    raw["callbacks"]["progress"] = {"_target_": "progress"}
    raw["callbacks"]["samples"] = {"_target_": "samples", "num_images": 4, "every_n_epochs": 1, "stages": ["test"]}
    raw["training"].update(
        optimizer={"_target_": "SGD", "lr": 0.0},
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=2,
    )
    return write_yaml("per_source.yaml", yaml.safe_dump(raw))


def _recording_catalog() -> tuple[_FullRecordingTracker, ComponentCatalog]:
    tracker = _FullRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record_all")(lambda: tracker)
    return tracker, catalog


def test_per_source_test_eval_run_and_standalone_checkpoint(
    classification_config: Callable[[], Path],
    write_yaml: Callable[[str, str], Path],
    tmp_path: Path,
) -> None:
    config_path = _build_per_source_config(classification_config(), write_yaml, tmp_path)
    tracker, catalog = _recording_catalog()

    cfg = load_config(config_path)
    result = run_experiment(cfg, catalog=catalog)

    # Overall scalars live in metrics; per-source scalars live in by_source without per-class/confusion entries.
    assert "test/shade/accuracy" in result.metrics
    assert not any(k.startswith("test/source/") for k in result.metrics)
    assert list(result.by_source) == ["clinic", "web"]
    assert "test/shade/accuracy" in result.by_source["clinic"]
    assert "test/shade/accuracy" in result.by_source["web"]
    assert "test/mask/iou" in result.by_source["clinic"]
    assert "test/age/mae" in result.by_source["web"]
    for source_metrics in result.by_source.values():
        assert not any("per_class" in k or "confusion" in k for k in source_metrics)

    # Balanced test split (3 clinic + 3 web): overall MAE is exact mean of the two source MAEs.
    assert (
        result.by_source["clinic"]["test/age/mae"] + result.by_source["web"]["test/age/mae"]
    ) / 2.0 == pytest.approx(result.metrics["test/age/mae"], rel=1e-5, abs=1e-5)

    # ClearML chart routing attaches test/<source> points onto the overall metric chart title.
    routed = {key: cs for key, _val, _step, cs in tracker.scalars if key.startswith("test/source/") and cs is not None}
    assert routed["test/source/clinic/shade/accuracy"] == ("shade/accuracy", "test/clinic")
    assert routed["test/source/web/age/mae"] == ("age/mae", "test/web")

    # Summary (Single Values) contains ONLY overall test metrics (zero per-source keys).
    assert len(tracker.summaries) == 1
    summary = tracker.summaries[0]
    assert "shade/accuracy" in summary
    assert "age/mae" in summary
    assert not any("source" in key for key in summary)

    # Console/run.log includes the Test by source table and hides source/* rows from progress table.
    run_log = (cfg.run.output_dir / "run.log").read_text(encoding="utf-8")
    assert "Test by source" in run_log
    assert "Overall" in run_log
    assert "clinic" in run_log
    assert "web" in run_log
    assert "source/clinic/" not in run_log
    assert "source/web/" not in run_log

    # SampleGrid HTML preserves exact source order and image filenames.
    assert len(tracker.pages) == 1
    payload = extract_html_payload(tracker.pages[0][2], script_id="mlviz-data")
    assert [sample["metadata"]["source"] for sample in payload["samples"]] == ["clinic", "web", "clinic", "web"]
    assert [Path(sample["source"]).name for sample in payload["samples"]] == [
        "18.png",
        "19.png",
        "20.png",
        "21.png",
    ]

    # Standalone checkpoint evaluation (mlfw test) matches run_experiment test metrics and by_source exactly.
    assert result.best_checkpoint is not None
    eval_tracker, eval_catalog = _recording_catalog()
    evaluation = evaluate_checkpoint(cfg, checkpoint=result.best_checkpoint, catalog=eval_catalog)
    run_test_metrics = {key: value for key, value in result.metrics.items() if key.startswith("test/")}
    assert set(evaluation.metrics) == set(run_test_metrics)
    for key, expected in run_test_metrics.items():
        assert evaluation.metrics[key] == pytest.approx(expected, rel=1e-5, abs=1e-5), key
    assert list(evaluation.by_source) == list(result.by_source)
    for source, expected_source_metrics in result.by_source.items():
        assert set(evaluation.by_source[source]) == set(expected_source_metrics)
        for key, expected in expected_source_metrics.items():
            assert evaluation.by_source[source][key] == pytest.approx(expected, rel=1e-5, abs=1e-5), f"{source}:{key}"
    assert len(eval_tracker.summaries) == 1
    assert not any("source" in key for key in eval_tracker.summaries[0])

    # Real `mlfw test` CLI renders Test by source and excludes per-source keys from Test Metrics.
    _cli_tracker, cli_catalog = _recording_catalog()
    cli_res = CliRunner().invoke(
        create_app(cli_catalog),
        ["test", "--checkpoint", str(result.best_checkpoint), "--config", str(config_path)],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "Test Metrics" in cli_res.output
    assert "Test by source" in cli_res.output
    assert "test/source/" not in cli_res.output
