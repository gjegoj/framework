"""Unit and integration tests for training.profiler configuration, validation, and artifact isolation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from lightning.pytorch.profilers import AdvancedProfiler, PyTorchProfiler, SimpleProfiler

from mlfw.config import ComponentConfig, ProfilerConfig, load_config
from mlfw.core import ArtifactKind, ArtifactTracker, Category, ComponentCatalog, ConfigError
from mlfw.pipeline import evaluate_checkpoint, load_builtin_packages, run_experiment, validate_experiment
from mlfw.pipeline.trainer import build_profiler
from unit.pipeline.test_build import make_config
from unit.pipeline.test_tracking import RecordingTracker


def test_build_profiler_selects_backend_applies_defaults_and_honors_overrides(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    assert build_profiler(config) is None

    default_dir = config.run.output_dir / "profiler"

    config.training.profiler = ProfilerConfig(kind="simple")
    simple = build_profiler(config)
    assert isinstance(simple, SimpleProfiler)
    assert simple.dirpath == default_dir
    assert simple.filename == "profile"
    assert not default_dir.exists()

    config.training.profiler = ProfilerConfig(kind="advanced")
    advanced = build_profiler(config)
    assert isinstance(advanced, AdvancedProfiler)
    assert advanced.dirpath == default_dir
    assert advanced.filename == "profile"
    assert not default_dir.exists()

    config.training.profiler = ProfilerConfig(kind="pytorch")
    pytorch = build_profiler(config)
    assert isinstance(pytorch, PyTorchProfiler)
    assert pytorch.dirpath == default_dir
    assert pytorch.filename == "profile"
    assert pytorch._row_limit == 40
    assert pytorch._profiler_kwargs["record_shapes"] is True
    assert pytorch._profiler_kwargs["profile_memory"] is True
    assert not default_dir.exists()

    custom_dir = tmp_path / "custom_prof"
    config.training.profiler = ProfilerConfig.model_validate(
        {
            "kind": "pytorch",
            "dirpath": custom_dir,
            "filename": None,
            "row_limit": 15,
            "with_stack": True,
        }
    )
    overridden = build_profiler(config)
    assert isinstance(overridden, PyTorchProfiler)
    assert overridden.dirpath == custom_dir
    assert overridden.filename is None
    assert overridden._row_limit == 15
    assert overridden._profiler_kwargs["with_stack"] is True
    assert not custom_dir.exists()


@pytest.mark.parametrize(
    ("profiler_payload", "match"),
    [
        (
            {"kind": "simple", "with_stack": True},
            r"training\.profiler\.with_stack is not a valid SimpleProfiler option",
        ),
        ({"kind": "pytorch", "record_shape": True}, r"training\.profiler\.record_shape"),
        ({"kind": "pytorch", "sort_by_key": "bogus"}, r"Invalid training\.profiler option for 'pytorch'"),
        ({"kind": "pytorch", "table_kwargs": {"bogus": 1}}, r"Invalid training\.profiler option for 'pytorch'"),
        ({"kind": "pytorch", "schedule": "not_callable"}, r"Invalid training\.profiler option for 'pytorch'"),
    ],
)
def test_validate_experiment_rejects_invalid_profiler_options_without_creating_files(
    tmp_path: Path,
    profiler_payload: dict[str, Any],
    match: str,
) -> None:
    config = make_config(tmp_path)
    config.training.profiler = ProfilerConfig.model_validate(profiler_payload)
    with pytest.raises(ConfigError, match=match):
        validate_experiment(config)
    assert not (config.run.output_dir / "profiler").exists()


def test_run_experiment_writes_local_profiler_reports_and_evaluate_checkpoint_skips_profiling(
    tmp_path: Path,
) -> None:
    class _ArtifactRecordingTracker(RecordingTracker, ArtifactTracker):
        def __init__(self) -> None:
            super().__init__()
            self.artifacts: list[tuple[Path, ArtifactKind | str]] = []

        def log_artifact(
            self,
            path: Path,
            *,
            sidecars: Sequence[Path] = (),
            kind: ArtifactKind | str = ArtifactKind.ARTIFACT,
        ) -> None:
            del sidecars
            self.artifacts.append((path, kind))

    tracker = _ArtifactRecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)

    simple_dir = tmp_path / "simple"
    simple_dir.mkdir()
    simple_cfg = make_config(simple_dir)
    simple_cfg.training.profiler = ProfilerConfig(kind="simple")
    simple_cfg.tracking = {"record": ComponentConfig(target="record")}
    run_experiment(simple_cfg, catalog=catalog)

    simple_prof_dir = simple_cfg.run.output_dir / "profiler"
    assert (simple_prof_dir / "fit-profile.txt").is_file()
    assert not any("profile" in str(path) for path, _kind in tracker.artifacts)

    pt_dir = tmp_path / "pytorch"
    pt_dir.mkdir()
    pt_cfg = make_config(pt_dir)
    assert pt_cfg.data.split is not None
    pt_cfg.data.split = pt_cfg.data.split.model_copy(update={"test_size": 0.25})
    pt_cfg.training.profiler = ProfilerConfig(kind="pytorch")
    pt_cfg.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        monitor="val/loss",
        mode="min",
        dirpath=pt_dir / "ckpts",
    )
    pt_result = run_experiment(pt_cfg)
    assert pt_result.best_checkpoint is not None

    pt_prof_dir = pt_cfg.run.output_dir / "profiler"
    assert (pt_prof_dir / "fit-profile.txt").is_file()
    assert list(pt_prof_dir.glob("*.pt.trace.json"))

    saved_cfg = load_config(pt_cfg.run.output_dir / "config.yaml")
    assert saved_cfg.training.profiler == ProfilerConfig(kind="pytorch", dirpath=None, filename="profile")
    saved_cfg.run.output_dir = tmp_path / "standalone_eval"
    evaluate_checkpoint(saved_cfg, checkpoint=pt_result.best_checkpoint)
    assert not (saved_cfg.run.output_dir / "profiler").exists()


def test_build_experiment_populates_profiler_without_creating_files(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment

    disabled_dir = tmp_path / "disabled"
    disabled_dir.mkdir()
    assert build_experiment(make_config(disabled_dir)).profiler is None

    enabled_dir = tmp_path / "enabled"
    enabled_dir.mkdir()
    cfg = make_config(enabled_dir)
    cfg.training.profiler = ProfilerConfig(kind="simple")
    built = build_experiment(cfg)
    assert isinstance(built.profiler, SimpleProfiler)
    assert not (cfg.run.output_dir / "profiler").exists()
