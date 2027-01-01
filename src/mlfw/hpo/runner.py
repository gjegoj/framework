"""Optuna sampler/pruner resolution, trial monitoring, pre-flight validation, and execution."""

from __future__ import annotations

import csv
import gc
import io
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightning
import torch
from lightning.pytorch.callbacks import Callback
from torch import Tensor

from mlfw.config import (
    PRUNE_NULL_SECTIONS,
    ComponentConfig,
    ExperimentConfig,
    HpoConfig,
    SearchNode,
    format_config_yaml,
    format_hpo_yaml,
    instantiate,
    load_config,
    load_hpo_config,
    load_raw_config,
    resolve_callable,
)
from mlfw.core import ComponentCatalog, ConfigError, FrameworkError, Registry, RegistryError
from mlfw.hpo.space import (
    build_grid_search_space,
    format_dotlist_override,
    sample_validation_cases,
    suggest_trial,
)
from mlfw.pipeline import run_experiment, validate_experiment
from mlfw.tracking import ClearMLHpoSnapshot, ClearMLHpoSummary, ClearMLTracker

log = logging.getLogger(__name__)

_MODEL_CHECKPOINT_TARGETS = frozenset({"ModelCheckpoint", "lightning.pytorch.callbacks.ModelCheckpoint"})
_CLEARML_TARGETS = frozenset({"clearml", "mlfw.tracking.ClearMLTracker", "mlfw.tracking.clearml.ClearMLTracker"})
_TRIALS_FIXED_COLUMNS = (
    "number",
    "state",
    "value",
    "best_epoch",
    "run_dir",
    "clearml_task_id",
    "stop_reason",
    "failure_reason",
)


class _TrialRuntimeError(Exception):
    """Internal wrapper marking a trial failure so Optuna records state FAIL cleanly."""


@dataclass(frozen=True)
class TrialOutcome:
    """Result summary returned by :func:`run_trial`.

    Attributes:
        value (float | None): Best observed objective metric value, or ``None`` if non-finite on epoch 0.
        best_epoch (int | None): Epoch index achieving ``value``, or ``None`` if no finite reading occurred.
        pruned (bool): Whether the trial stopped early due to pruning or a non-finite objective metric.
        stop_reason (str | None): Machine-readable early-stop reason, or ``None`` when training completed.
        run_dir (Path): Output directory created for the trial run.
        clearml_task_id (str | None): ClearML task ID if a ClearML tracker ran, otherwise ``None``.
        best_checkpoint (Path | None): Best checkpoint path produced by the trial, if any.
    """

    value: float | None
    best_epoch: int | None
    pruned: bool
    stop_reason: str | None
    run_dir: Path
    clearml_task_id: str | None
    best_checkpoint: Path | None


@dataclass(frozen=True)
class TrialRecord:
    """Persisted record of one trial in an HPO study.

    Attributes:
        number (int): Zero-based Optuna trial number.
        state (str): Trial terminal state name (e.g. ``"COMPLETE"``, ``"PRUNED"``, ``"FAIL"``).
        value (float | None): Reported objective value, if any.
        best_epoch (int | None): Epoch achieving ``value``, if recorded.
        params (dict[str, Any]): Clean user-facing parameter mapping sampled for this trial.
        run_dir (Path | None): Trial output directory, if created.
        clearml_task_id (str | None): ClearML task ID associated with the trial, if any.
        stop_reason (str | None): Early-stop reason for pruned/non-finite trials, if any.
        failure_reason (str | None): Formatted exception summary for failed trials, if any.
    """

    number: int
    state: str
    value: float | None
    best_epoch: int | None
    params: dict[str, Any]
    run_dir: Path | None
    clearml_task_id: str | None
    stop_reason: str | None
    failure_reason: str | None


@dataclass(frozen=True)
class HpoResult:
    """Summary returned by :func:`run_hpo`.

    Attributes:
        study_dir (Path): Root directory holding study database and artifacts.
        study_db (Path): Path to the Optuna SQLite database file (``study.db``).
        trials_csv (Path): Path to the atomically written ``trials.csv`` table.
        best_config_path (Path | None): Path to ``best_config.yaml`` if at least one trial completed.
        best_trial_number (int | None): Trial number achieving the best objective value, if any.
        best_value (float | None): Best objective value across completed trials, if any.
        counts (dict[str, int]): Counts keyed by ``"complete"``, ``"pruned"``, and ``"failed"``.
        trials (list[TrialRecord]): Ordered list of all trials recorded in the study.
        summary_task_id (str | None): ClearML optimizer summary task ID if published, otherwise ``None``.
    """

    study_dir: Path
    study_db: Path
    trials_csv: Path
    best_config_path: Path | None
    best_trial_number: int | None
    best_value: float | None
    counts: dict[str, int]
    trials: list[TrialRecord]
    summary_task_id: str | None


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:
        raise ConfigError(
            "Install the 'hpo' extra (e.g. `uv sync --extra hpo` or `pip install 'mlfw[hpo]'`) to enable HPO."
        ) from exc
    return optuna


def _optuna_sampler_registry(optuna: Any) -> Registry[Any]:
    base_sampler = optuna.samplers.BaseSampler
    return Registry(
        "optuna.samplers",
        fallback_modules="optuna.samplers",
        fallback_filter=lambda obj: isinstance(obj, type) and issubclass(obj, base_sampler) and obj is not base_sampler,
    )


def _optuna_pruner_registry(optuna: Any) -> Registry[Any]:
    base_pruner = optuna.pruners.BasePruner
    return Registry(
        "optuna.pruners",
        fallback_modules="optuna.pruners",
        fallback_filter=lambda obj: isinstance(obj, type) and issubclass(obj, base_pruner) and obj is not base_pruner,
    )


def _validate_wrapped_pruner(pruner: ComponentConfig, target_callable: Any, optuna: Any) -> None:
    if not (isinstance(target_callable, type) and issubclass(target_callable, optuna.pruners.PatientPruner)):
        return
    extra = pruner.extra_kwargs()
    if "wrapped_pruner" not in extra:
        return
    wrapped = extra["wrapped_pruner"]
    if (
        wrapped is None
        or isinstance(wrapped, optuna.pruners.BasePruner | ComponentConfig)
        or (isinstance(wrapped, Mapping) and "_target_" in wrapped)
    ):
        return
    raise ConfigError(
        f"Pruner '{pruner.target}' expects 'wrapped_pruner' to be null or a pruner component with '_target_', "
        f"got {type(wrapped).__name__}: {wrapped!r}."
    )


def _format_pruner_name(pruner: ComponentConfig | None) -> str | None:
    if pruner is None:
        return None
    extra = pruner.extra_kwargs()
    if "wrapped_pruner" in extra:
        wrapped = extra["wrapped_pruner"]
        if wrapped is None:
            return f"{pruner.target}(None)"
        if isinstance(wrapped, ComponentConfig):
            return f"{pruner.target}({_format_pruner_name(wrapped)})"
        if isinstance(wrapped, Mapping):
            target = wrapped.get("_target_")
            if isinstance(target, str) and target.strip():
                return f"{pruner.target}({target.strip()})"
    return pruner.target


def resolve_optuna_sampler(
    sampler: ComponentConfig | None,
    search_space: Mapping[str, SearchNode],
) -> tuple[Any, int | None]:
    """Resolve and construct an Optuna sampler from configuration.

    Nested ``_target_`` mappings are resolved recursively via :func:`mlfw.config.instantiate`.

    Args:
        sampler (ComponentConfig | None): Sampler declaration, or ``None`` for ``TPESampler()``.
        search_space (Mapping[str, SearchNode]): Validated HPO search space used when building ``GridSampler``.

    Returns:
        Tuple of ``(sampler_instance, grid_size_or_none)``.

    Raises:
        ConfigError: If Optuna is unavailable, the sampler target cannot be resolved, or arguments are invalid.
    """
    optuna = _import_optuna()
    if sampler is None:
        return optuna.samplers.TPESampler(), None

    registry = _optuna_sampler_registry(optuna)
    try:
        target_callable = resolve_callable(sampler, registry)
    except ConfigError:
        raise
    except RegistryError as exc:
        raise ConfigError(str(exc)) from exc

    grid_size: int | None = None
    injected: dict[str, Any] = {}
    if isinstance(target_callable, type) and issubclass(target_callable, optuna.samplers.GridSampler):
        if "search_space" in sampler.extra_kwargs():
            raise ConfigError("sampler.search_space is managed automatically for GridSampler from HPO 'search_space'.")
        grid_dict, grid_size = build_grid_search_space(search_space)
        injected["search_space"] = grid_dict

    try:
        instance = instantiate(sampler, registry, **injected)
    except ConfigError:
        raise
    except (RegistryError, ValueError) as exc:
        raise ConfigError(f"Failed to construct sampler '{sampler.target}': {exc}") from exc
    return instance, grid_size


def resolve_optuna_pruner(pruner: ComponentConfig | None) -> Any:
    """Resolve and construct an Optuna pruner from configuration.

    Nested ``_target_`` mappings (such as ``PatientPruner.wrapped_pruner``) are resolved recursively
    via :func:`mlfw.config.instantiate`.

    Args:
        pruner (ComponentConfig | None): Pruner declaration, or ``None`` for ``NopPruner()``.

    Returns:
        Constructed Optuna pruner instance.

    Raises:
        ConfigError: If Optuna is unavailable, the pruner target cannot be resolved, or arguments are invalid.
    """
    optuna = _import_optuna()
    if pruner is None:
        return optuna.pruners.NopPruner()

    registry = _optuna_pruner_registry(optuna)
    try:
        target_callable = resolve_callable(pruner, registry)
    except ConfigError:
        raise
    except RegistryError as exc:
        raise ConfigError(str(exc)) from exc

    _validate_wrapped_pruner(pruner, target_callable, optuna)
    try:
        return instantiate(pruner, registry)
    except ConfigError:
        raise
    except (RegistryError, ValueError) as exc:
        raise ConfigError(f"Failed to construct pruner '{pruner.target}': {exc}") from exc


def _build_checkpoint_overrides(
    raw_config: Mapping[str, Any],
    *,
    keep_checkpoints: Literal["best", "all", "none"],
    metric: str,
    direction: Literal["minimize", "maximize"],
) -> list[str]:
    callbacks = raw_config.get("callbacks")
    ckpt_entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(callbacks, Mapping):
        for name, entry in callbacks.items():
            if isinstance(entry, Mapping) and entry.get("_target_") in _MODEL_CHECKPOINT_TARGETS:
                ckpt_entries.append((str(name), entry))

    if keep_checkpoints == "none":
        return [f"callbacks.{name}=null" for name, _ in ckpt_entries]

    if not ckpt_entries:
        if keep_checkpoints == "best":
            log.warning(
                "No ModelCheckpoint callback found in base config while keep_checkpoints='best'; "
                "trials will not save checkpoints."
            )
        return []

    overrides: list[str] = [
        format_dotlist_override(f"callbacks.{name}.dirpath", "${run.output_dir}/checkpoints")
        for name, _ in ckpt_entries
    ]
    tracking = [name for name, entry in ckpt_entries if entry.get("save_top_k", 1) != 0]
    if len(tracking) == 1:
        mode = "min" if direction == "minimize" else "max"
        overrides.append(format_dotlist_override(f"callbacks.{tracking[0]}.monitor", metric))
        overrides.append(format_dotlist_override(f"callbacks.{tracking[0]}.mode", mode))
    return overrides


def _merge_clearml_tags(base_tags: Sequence[Any], extra_tags: Sequence[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in (*base_tags, *extra_tags):
        if item is None:
            continue
        if isinstance(item, str):
            cleaned = item.strip()
        elif isinstance(item, int | float) and not isinstance(item, bool) and math.isfinite(item):
            cleaned = str(item)
        else:
            continue
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


def _build_clearml_overrides(
    raw_config: Mapping[str, Any],
    *,
    run_name: str,
    clearml_project: str | None,
    clearml_tags: Sequence[str],
) -> list[str]:
    tracking = raw_config.get("tracking")
    if not isinstance(tracking, Mapping):
        return []
    overrides: list[str] = []
    for name, entry in tracking.items():
        if not isinstance(entry, Mapping) or entry.get("_target_") not in _CLEARML_TARGETS:
            continue
        if clearml_project is not None:
            overrides.append(format_dotlist_override(f"tracking.{name}.project_name", clearml_project))
        overrides.append(format_dotlist_override(f"tracking.{name}.task_name", run_name))
        raw_tags = entry.get("tags")
        base_tags = list(raw_tags) if isinstance(raw_tags, list | tuple) else []
        merged_tags = _merge_clearml_tags(base_tags, ("hpo", *clearml_tags))
        overrides.append(format_dotlist_override(f"tracking.{name}.tags", merged_tags))
    return overrides


def _build_export_disable_overrides(raw_config: Mapping[str, Any]) -> list[str]:
    export = raw_config.get("export")
    if not isinstance(export, Mapping):
        return []
    return [f"export.{name}=null" for name, entry in export.items() if entry is not None]


def _available_validation_metrics(exp_config: ExperimentConfig) -> list[str]:
    available: list[str] = []
    if any(task.weight > 0 for task in exp_config.tasks.values()):
        available.append("val/loss")
    for task_name, task in exp_config.tasks.items():
        if task.loss is not None:
            available.append(f"val/{task_name}/loss")
        for metric_name in task.metrics:
            available.append(f"val/{task_name}/{metric_name}")
    return sorted(available)


def _validate_objective_metric(exp_config: ExperimentConfig, metric: str) -> None:
    if metric == "val/loss":
        if not any(task.weight > 0 for task in exp_config.tasks.values()):
            raise ConfigError(
                f"HPO objective metric 'val/loss' is unavailable because all task weights are zero. "
                f"Available validation metrics: {_available_validation_metrics(exp_config)}."
            )
        return

    task_name, sep, remainder = metric.removeprefix("val/").partition("/")
    task = exp_config.tasks.get(task_name) if sep and remainder else None
    if task is not None:
        if remainder == "loss" and task.loss is not None:
            return
        if any(remainder == name or remainder.startswith(f"{name}/") for name in task.metrics):
            return
    raise ConfigError(
        f"HPO objective metric '{metric}' is not defined in the experiment config. "
        f"Available validation metrics: {_available_validation_metrics(exp_config)}."
    )


def validate_hpo(config: HpoConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Validate an HPO config, Optuna components, objective metric, and all choice branches.

    Args:
        config (HpoConfig): Validated HPO study configuration.
        catalog (ComponentCatalog | None): Optional component catalog; defaults to process builtins.

    Returns:
        Component catalog used to validate all representative experiment configurations.

    Raises:
        ConfigError: If ``base_config`` is missing, Optuna components are invalid, or any
            validation case fails experiment or objective metric validation.
    """
    if not config.base_config.is_file():
        raise ConfigError(f"Base experiment config file not found: '{config.base_config}'.")

    resolve_optuna_sampler(config.sampler, config.search_space)
    resolve_optuna_pruner(config.pruner)

    fixed_overrides = [format_dotlist_override(key, value) for key, value in config.overrides.items()]
    resolved_catalog = catalog
    for case in sample_validation_cases(config.search_space):
        exp_config = load_config(config.base_config, overrides=[*fixed_overrides, *case])
        resolved_catalog = validate_experiment(exp_config, catalog=resolved_catalog)
        _validate_objective_metric(exp_config, config.objective.metric)
    assert resolved_catalog is not None
    return resolved_catalog


def _to_scalar_float(raw_value: Any) -> float:
    return float(raw_value.detach().cpu().item()) if isinstance(raw_value, Tensor) else float(raw_value)


def _snapshot_val_summary(callback_metrics: Mapping[str, Any], pl_module: Any) -> dict[str, float]:
    hidden_fn = getattr(pl_module, "hidden_metric_keys", None)
    hidden_keys: set[str] = set(hidden_fn()) if callable(hidden_fn) else set()
    summary: dict[str, float] = {}
    for key in sorted(callback_metrics):
        if key in hidden_keys or not key.startswith("val/"):
            continue
        value = _to_scalar_float(callback_metrics[key])
        if not math.isfinite(value):
            continue
        rounded = float(f"{value:.3g}")
        summary[key.removeprefix("val/")] = 0.0 if rounded == 0.0 else rounded
    return summary


class _TrialMonitor(Callback):
    """Report validation objective to Optuna and stop pruned or non-finite trials cooperatively."""

    def __init__(
        self,
        *,
        trial: Any,
        metric: str,
        direction: Literal["minimize", "maximize"],
        sampled_params: Mapping[str, Any],
    ) -> None:
        super().__init__()
        self.trial = trial
        self.metric = metric
        self.direction = direction
        self.sampled_params = dict(sampled_params)
        self.best_value: float | None = None
        self.best_epoch: int | None = None
        self.best_val_summary: dict[str, float] = {}
        self.pruned = False
        self.non_finite = False
        self.stop_reason: str | None = None
        self._clearml_trackers: list[ClearMLTracker] = []
        self._summary_loggers: list[Any] = []

    @property
    def clearml_task_id(self) -> str | None:
        """ID of the first ClearML task observed during fit, if any."""
        for tracker in self._clearml_trackers:
            if tracker.last_task_id is not None:
                return tracker.last_task_id
        return None

    def _collect_loggers(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> list[Any]:
        seen: set[int] = set()
        found: list[Any] = []
        for source in (getattr(trainer, "loggers", ()), getattr(pl_module, "loggers", ())):
            for logger in source or ():
                if id(logger) not in seen:
                    seen.add(id(logger))
                    found.append(logger)
        return found

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._clearml_trackers = []
        self._summary_loggers = []
        for logger in self._collect_loggers(trainer, pl_module):
            if callable(getattr(logger, "log_summary", None)):
                self._summary_loggers.append(logger)
            tracker = getattr(logger, "tracker", None)
            if isinstance(tracker, ClearMLTracker):
                self._clearml_trackers.append(tracker)
                if trainer.is_global_zero:
                    tracker.log_extra_params("hpo", self.sampled_params)

    def on_validation_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        if trainer.sanity_checking or self.pruned or self.non_finite:
            return
        callback_metrics = trainer.callback_metrics
        if self.metric not in callback_metrics:
            available = sorted(key for key in callback_metrics if key.startswith("val/"))
            raise ConfigError(
                f"HPO objective metric '{self.metric}' was not logged during validation. "
                f"Available 'val/*' keys: {available}."
            )

        value = _to_scalar_float(callback_metrics[self.metric])
        if not math.isfinite(value):
            self.non_finite = True
            self.stop_reason = "non_finite_metric"
            trainer.should_stop = True
            return

        epoch = int(trainer.current_epoch)
        is_better = self.best_value is None or (
            value < self.best_value if self.direction == "minimize" else value > self.best_value
        )
        if is_better:
            self.best_value = value
            self.best_epoch = epoch
            self.best_val_summary = _snapshot_val_summary(callback_metrics, pl_module)

        self.trial.report(value, step=epoch)
        if self.trial.should_prune():
            self.pruned = True
            self.stop_reason = f"pruned_at_epoch_{epoch}"
            trainer.should_stop = True

    def on_fit_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        _ = pl_module
        if self.best_value is None and not self.non_finite:
            raise ConfigError(f"HPO trial produced no validation reading for '{self.metric}'.")
        if self.best_value is not None:
            summary = {**self.best_val_summary, "hpo/objective": self.best_value}
            for logger in self._summary_loggers:
                logger.log_summary(summary)
        if trainer.is_global_zero and (self.pruned or self.non_finite):
            reason = self.stop_reason or "pruned"
            for tracker in self._clearml_trackers:
                tracker.mark_aborted(reason, tag="pruned")


def run_trial(
    trial: Any,
    *,
    base_config: Path,
    overrides: Sequence[str],
    sampled_params: Mapping[str, Any],
    metric: str,
    direction: Literal["minimize", "maximize"],
    run_name: str,
    output_dir: Path,
    keep_checkpoints: Literal["best", "all", "none"] = "best",
    fixed_overrides: Sequence[str] = (),
    clearml_project: str | None = None,
    clearml_tags: Sequence[str] = (),
    catalog: ComponentCatalog | None = None,
) -> TrialOutcome:
    """Execute a single HPO trial using :func:`mlfw.pipeline.run_experiment`.

    Args:
        trial (Any): Optuna trial (or compatible mock) exposing ``report`` and ``should_prune``.
        base_config (Path): Base experiment YAML path.
        overrides (Sequence[str]): Dotlist overrides sampled for this trial.
        sampled_params (Mapping[str, Any]): Clean user-facing parameter mapping recorded to ClearML.
        metric (str): Validation metric key to optimize (must start with ``val/``).
        direction (Literal["minimize", "maximize"]): Optimization direction.
        run_name (str): Trial run name (also forwarded to ClearML ``task_name``).
        output_dir (Path): Dedicated trial output directory.
        keep_checkpoints (Literal["best", "all", "none"]): Checkpoint retention policy.
        fixed_overrides (Sequence[str]): Static study-level dotlist overrides applied to every trial.
        clearml_project (str | None): Optional ClearML project name override.
        clearml_tags (Sequence[str]): Additional ClearML tags appended after ``"hpo"``.
        catalog (ComponentCatalog | None): Optional component catalog; defaults to process builtins.

    Returns:
        :class:`TrialOutcome` summarizing objective value, pruning status, output dir, and ClearML task ID.
    """
    system_identity = [
        format_dotlist_override("run.name", run_name),
        format_dotlist_override("run.output_dir", str(output_dir)),
    ]
    raw_config = load_raw_config(
        base_config,
        overrides=[*fixed_overrides, *overrides, *system_identity],
        prune_null_sections=PRUNE_NULL_SECTIONS,
    )
    ckpt_overrides = _build_checkpoint_overrides(
        raw_config,
        keep_checkpoints=keep_checkpoints,
        metric=metric,
        direction=direction,
    )
    enforced_ckpt_overrides: list[str] = []
    default_ckpt_overrides: list[str] = []
    for item in ckpt_overrides:
        key, _, value = item.partition("=")
        if value == "null" or key.endswith(".dirpath"):
            enforced_ckpt_overrides.append(item)
        else:
            default_ckpt_overrides.append(item)

    hpo_defaults = ["run.test=false", *default_ckpt_overrides]
    enforced_overrides = [*_build_export_disable_overrides(raw_config), *enforced_ckpt_overrides]
    clearml_overrides = _build_clearml_overrides(
        raw_config,
        run_name=run_name,
        clearml_project=clearml_project,
        clearml_tags=clearml_tags,
    )
    exp_config = load_config(
        base_config,
        overrides=[
            *hpo_defaults,
            *fixed_overrides,
            *overrides,
            *enforced_overrides,
            *system_identity,
            *clearml_overrides,
        ],
    )
    monitor = _TrialMonitor(
        trial=trial,
        metric=metric,
        direction=direction,
        sampled_params=sampled_params,
    )
    result = run_experiment(exp_config, catalog=catalog, extra_callbacks=[monitor])
    return TrialOutcome(
        value=monitor.best_value,
        best_epoch=monitor.best_epoch,
        pruned=monitor.pruned or monitor.non_finite,
        stop_reason=monitor.stop_reason,
        run_dir=result.run_dir,
        clearml_task_id=monitor.clearml_task_id,
        best_checkpoint=result.best_checkpoint,
    )


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _detect_clearml_config(raw_config: Mapping[str, Any]) -> tuple[bool, str | bool | None]:
    tracking = raw_config.get("tracking")
    if not isinstance(tracking, Mapping):
        return False, None
    for entry in tracking.values():
        if isinstance(entry, Mapping) and entry.get("_target_") in _CLEARML_TARGETS:
            raw_uri = entry.get("output_uri")
            output_uri = raw_uri if isinstance(raw_uri, str | bool) else None
            return True, output_uri
    return False, None


def _validate_resume(study: Any, config: HpoConfig, hpo_yaml_path: Path) -> None:
    if not (study.trials or "objective_metric" in study.user_attrs or hpo_yaml_path.exists()):
        return

    existing_direction = study.direction.name.lower()
    if existing_direction != config.objective.direction:
        raise ConfigError(
            f"Cannot resume HPO study '{config.name}': objective.direction mismatch "
            f"(existing='{existing_direction}', requested='{config.objective.direction}')."
        )
    saved_metric = study.user_attrs.get("objective_metric")
    if saved_metric is not None and saved_metric != config.objective.metric:
        raise ConfigError(
            f"Cannot resume HPO study '{config.name}': objective.metric mismatch "
            f"(existing='{saved_metric}', requested='{config.objective.metric}')."
        )

    if not hpo_yaml_path.exists():
        return
    try:
        saved = load_hpo_config(hpo_yaml_path)
    except ConfigError as exc:
        log.warning("Could not read saved HPO snapshot '%s' during resume check: %s", hpo_yaml_path, exc)
        return

    changed: list[str] = []
    if saved.base_config.resolve() != config.base_config.resolve():
        changed.append("base_config")
    if saved.overrides != config.overrides:
        changed.append("overrides")
    if saved.search_space != config.search_space:
        changed.append("search_space")
    if changed:
        log.warning(
            "Resuming HPO study '%s' with modified %s; continuing with updated configuration.",
            config.name,
            ", ".join(changed),
        )


def _format_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict | list):
        return json.dumps(value, ensure_ascii=False)
    return value


def _build_trial_records(study: Any) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    for trial in sorted(study.trials, key=lambda item: int(item.number)):
        attrs = trial.user_attrs
        raw_params = attrs.get("params")
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        raw_run_dir = attrs.get("run_dir")
        run_dir = Path(raw_run_dir) if isinstance(raw_run_dir, str) and raw_run_dir else None
        raw_epoch = attrs.get("best_epoch")
        best_epoch = int(raw_epoch) if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) else None
        raw_task_id = attrs.get("clearml_task_id")
        raw_stop = attrs.get("stop_reason")
        raw_failure = attrs.get("failure_reason")
        value = float(trial.value) if trial.value is not None else None
        records.append(
            TrialRecord(
                number=int(trial.number),
                state=str(trial.state.name),
                value=value,
                best_epoch=best_epoch,
                params=params,
                run_dir=run_dir,
                clearml_task_id=str(raw_task_id) if raw_task_id is not None else None,
                stop_reason=str(raw_stop) if raw_stop is not None else None,
                failure_reason=str(raw_failure) if raw_failure is not None else None,
            )
        )
    return records


def _build_trials_table(records: Sequence[TrialRecord]) -> list[list[Any]]:
    param_keys = sorted({key for record in records for key in record.params})
    header = [*_TRIALS_FIXED_COLUMNS, *(f"param.{key}" for key in param_keys)]
    rows: list[list[Any]] = [header]
    for record in records:
        row: list[Any] = [
            record.number,
            record.state,
            _format_cell(record.value),
            _format_cell(record.best_epoch),
            _format_cell(record.run_dir),
            _format_cell(record.clearml_task_id),
            _format_cell(record.stop_reason),
            _format_cell(record.failure_reason),
        ]
        row.extend(_format_cell(record.params.get(key)) for key in param_keys)
        rows.append(row)
    return rows


def _write_trials_csv(trials_csv: Path, table: Sequence[Sequence[Any]]) -> None:
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(table)
    _write_text_atomic(trials_csv, buffer.getvalue())


def _count_trials(study: Any, optuna: Any) -> dict[str, int]:
    trial_state = optuna.trial.TrialState
    complete = 0
    pruned = 0
    failed = 0
    for trial in study.trials:
        if trial.state == trial_state.COMPLETE:
            complete += 1
        elif trial.state == trial_state.PRUNED:
            pruned += 1
        elif trial.state == trial_state.FAIL:
            failed += 1
    return {"complete": complete, "pruned": pruned, "failed": failed}


def _best_complete_trial(study: Any, optuna: Any) -> Any | None:
    trial_state = optuna.trial.TrialState
    if not any(trial.state == trial_state.COMPLETE for trial in study.trials):
        return None
    return study.best_trial


def _write_best_config(
    best_config_path: Path,
    *,
    config: HpoConfig,
    fixed_overrides: Sequence[str],
    best_trial: Any,
) -> None:
    raw_overrides = best_trial.user_attrs.get("overrides")
    best_overrides: list[str] = json.loads(raw_overrides) if isinstance(raw_overrides, str) else []
    best_exp_config = load_config(
        config.base_config,
        overrides=[
            *fixed_overrides,
            *best_overrides,
            format_dotlist_override("run.name", f"{config.name}-best"),
        ],
    )
    _write_text_atomic(best_config_path, format_config_yaml(best_exp_config))


def _prune_non_best_checkpoints(study_dir: Path, best_trial_number: int) -> None:
    trials_root = study_dir / "trials"
    if not trials_root.is_dir():
        return
    keep_name = f"trial-{best_trial_number:03d}"
    for entry in trials_root.iterdir():
        if not entry.is_dir() or entry.name == keep_name:
            continue
        ckpt_dir = entry / "checkpoints"
        if ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir)


def _build_objective_history(
    records: Sequence[TrialRecord],
    *,
    direction: Literal["minimize", "maximize"],
) -> list[tuple[int, float, float]]:
    history: list[tuple[int, float, float]] = []
    best_so_far: float | None = None
    for record in records:
        if record.state != "COMPLETE" or record.value is None or not math.isfinite(record.value):
            continue
        if best_so_far is None:
            best_so_far = record.value
        elif direction == "minimize":
            best_so_far = min(best_so_far, record.value)
        else:
            best_so_far = max(best_so_far, record.value)
        history.append((record.number, record.value, best_so_far))
    return history


def _sync_study_artifacts(
    study: Any,
    optuna: Any,
    *,
    config: HpoConfig,
    fixed_overrides: Sequence[str],
    study_dir: Path,
    trials_csv: Path,
    best_config_path: Path,
) -> tuple[list[TrialRecord], list[list[Any]], Any | None]:
    records = _build_trial_records(study)
    table = _build_trials_table(records)
    _write_trials_csv(trials_csv, table)
    best_trial = _best_complete_trial(study, optuna)
    if best_trial is not None:
        _write_best_config(
            best_config_path,
            config=config,
            fixed_overrides=fixed_overrides,
            best_trial=best_trial,
        )
        if config.keep_checkpoints == "best":
            _prune_non_best_checkpoints(study_dir, int(best_trial.number))
    return records, table, best_trial


def _cleanup_after_failure() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class _StudyContext:
    study: Any
    study_dir: Path
    study_db: Path
    trials_csv: Path
    best_config_path: Path
    target_trials: int
    grid_size: int | None
    has_clearml: bool
    clearml_project: str | None
    clearml_tags: tuple[str, ...]
    clearml_output_uri: str | bool | None


def _prepare_study(config: HpoConfig, optuna: Any, fixed_overrides: Sequence[str]) -> _StudyContext:
    base_raw = load_raw_config(
        config.base_config,
        overrides=fixed_overrides,
        prune_null_sections=PRUNE_NULL_SECTIONS,
    )
    run_section = base_raw.get("run")
    base_project = str(run_section.get("project", "default")) if isinstance(run_section, Mapping) else "default"
    has_clearml, clearml_output_uri = _detect_clearml_config(base_raw)
    clearml_project = (config.clearml.project_name or f"{base_project}/hpo/{config.name}") if has_clearml else None
    clearml_tags = (f"study:{config.name}",) if has_clearml else ()

    study_dir = config.output_dir or Path("runs") / base_project / "hpo" / config.name
    study_dir.mkdir(parents=True, exist_ok=True)
    study_db = study_dir / "study.db"
    trials_csv = study_dir / "trials.csv"
    best_config_path = study_dir / "best_config.yaml"
    hpo_yaml_path = study_dir / "hpo.yaml"

    sampler, grid_size = resolve_optuna_sampler(config.sampler, config.search_space)
    pruner = resolve_optuna_pruner(config.pruner)
    target_trials = config.n_trials if config.n_trials is not None else (grid_size if grid_size is not None else 30)

    study = optuna.create_study(
        study_name=config.name,
        storage=f"sqlite:///{study_db.resolve()}",
        direction=config.objective.direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    _validate_resume(study, config, hpo_yaml_path)
    study.set_user_attr("objective_metric", config.objective.metric)
    study.set_user_attr("objective_direction", config.objective.direction)
    snapshot_config = config.model_copy(update={"base_config": config.base_config.resolve()})
    _write_text_atomic(hpo_yaml_path, format_hpo_yaml(snapshot_config))
    return _StudyContext(
        study=study,
        study_dir=study_dir,
        study_db=study_db,
        trials_csv=trials_csv,
        best_config_path=best_config_path,
        target_trials=target_trials,
        grid_size=grid_size,
        has_clearml=has_clearml,
        clearml_project=clearml_project,
        clearml_tags=clearml_tags,
        clearml_output_uri=clearml_output_uri,
    )


def _record_trial_outcome(trial: Any, outcome: TrialOutcome) -> None:
    trial.set_user_attr("run_dir", str(outcome.run_dir))
    if outcome.best_epoch is not None:
        trial.set_user_attr("best_epoch", outcome.best_epoch)
    if outcome.clearml_task_id is not None:
        trial.set_user_attr("clearml_task_id", outcome.clearml_task_id)
    if outcome.stop_reason is not None:
        trial.set_user_attr("stop_reason", outcome.stop_reason)


def _build_summary_snapshot(
    ctx: _StudyContext,
    optuna: Any,
    *,
    config: HpoConfig,
    records: Sequence[TrialRecord],
    table: Sequence[Sequence[Any]],
    counts: Mapping[str, int],
    best_trial: Any | None,
) -> ClearMLHpoSnapshot:
    param_importances: dict[str, float] | None = None
    if counts["complete"] >= 2:
        try:
            importances = optuna.importance.get_param_importances(ctx.study)
            param_importances = {str(key): float(val) for key, val in importances.items()}
        except Exception as exc:
            log.warning("Failed to compute Optuna parameter importances for '%s': %s", config.name, exc)

    best_params_raw = best_trial.user_attrs.get("params") if best_trial is not None else None
    best_params = dict(best_params_raw) if isinstance(best_params_raw, Mapping) else None
    best_obj = float(best_trial.value) if best_trial is not None and best_trial.value is not None else None
    best_num = int(best_trial.number) if best_trial is not None else None
    return ClearMLHpoSnapshot(
        trials_table=table,
        objective_history=_build_objective_history(records, direction=config.objective.direction),
        best_params=best_params,
        best_objective=best_obj,
        best_trial_number=best_num,
        counts=counts,
        param_importances=param_importances,
        best_config_path=ctx.best_config_path if best_trial is not None else None,
        trials_csv_path=ctx.trials_csv,
    )


def _is_grid_exhausted(study: Any, grid_size: int | None) -> bool:
    if grid_size is None:
        return False
    visited: set[str] = set()
    for trial in study.trials:
        raw_params = trial.user_attrs.get("params")
        params = dict(raw_params) if isinstance(raw_params, Mapping) else dict(trial.params)
        if params:
            visited.add(json.dumps(params, sort_keys=True, ensure_ascii=False))
    return len(visited) >= grid_size


def _has_work_to_run(ctx: _StudyContext, optuna: Any, deadline: float | None) -> bool:
    counts = _count_trials(ctx.study, optuna)
    remaining = max(0, ctx.target_trials - (counts["complete"] + counts["pruned"]))
    if remaining == 0 or _is_grid_exhausted(ctx.study, ctx.grid_size):
        return False
    return deadline is None or deadline - time.monotonic() > 0.0


def _run_study_loop(
    ctx: _StudyContext,
    optuna: Any,
    *,
    config: HpoConfig,
    fixed_overrides: Sequence[str],
    catalog: ComponentCatalog,
    deadline: float | None,
    on_trial_synced: Callable[[list[TrialRecord], list[list[Any]], Any | None], None] | None = None,
) -> FrameworkError | None:
    consecutive_failures = 0
    limit_error: FrameworkError | None = None

    def _objective(trial: Any) -> float:
        nonlocal consecutive_failures, limit_error
        sampled = suggest_trial(trial, config.search_space)
        trial.set_user_attr("params", sampled.params)
        trial.set_user_attr("overrides", json.dumps(sampled.overrides, ensure_ascii=False))
        trial_run_name = f"trial-{trial.number:03d}"
        try:
            outcome = run_trial(
                trial,
                base_config=config.base_config,
                overrides=sampled.overrides,
                sampled_params=sampled.params,
                metric=config.objective.metric,
                direction=config.objective.direction,
                run_name=trial_run_name,
                output_dir=ctx.study_dir / "trials" / trial_run_name,
                keep_checkpoints=config.keep_checkpoints,
                fixed_overrides=fixed_overrides,
                clearml_project=ctx.clearml_project,
                clearml_tags=ctx.clearml_tags,
                catalog=catalog,
            )
        except ConfigError, KeyboardInterrupt:
            raise
        except Exception as exc:
            failure_reason = f"{type(exc).__name__}: {exc}"
            trial.set_user_attr("failure_reason", failure_reason)
            log.warning("HPO trial %d failed: %s", trial.number, failure_reason)
            _cleanup_after_failure()
            consecutive_failures += 1
            if consecutive_failures >= config.max_consecutive_failures:
                limit_error = FrameworkError(
                    f"HPO study '{config.name}' aborted after {consecutive_failures} consecutive failed trials. "
                    f"Last error: {failure_reason}"
                )
                ctx.study.stop()
            raise _TrialRuntimeError(failure_reason) from exc

        _record_trial_outcome(trial, outcome)
        consecutive_failures = 0
        if outcome.pruned:
            raise optuna.TrialPruned(outcome.stop_reason or "pruned")
        if outcome.value is None:
            raise ConfigError(f"HPO trial {trial.number} completed without a finite objective value.")
        return outcome.value

    def _on_trial_end(_study: Any, _trial: Any) -> None:
        records, table, best_trial = _sync_study_artifacts(
            ctx.study,
            optuna,
            config=config,
            fixed_overrides=fixed_overrides,
            study_dir=ctx.study_dir,
            trials_csv=ctx.trials_csv,
            best_config_path=ctx.best_config_path,
        )
        if on_trial_synced is not None:
            on_trial_synced(records, table, best_trial)

    while True:
        if not _has_work_to_run(ctx, optuna, deadline):
            break
        counts = _count_trials(ctx.study, optuna)
        remaining = max(0, ctx.target_trials - (counts["complete"] + counts["pruned"]))
        remaining_timeout = deadline - time.monotonic() if deadline is not None else None
        if remaining_timeout is not None and remaining_timeout <= 0.0:
            break
        trials_before = len(ctx.study.trials)
        ctx.study.optimize(
            _objective,
            n_trials=remaining,
            timeout=remaining_timeout,
            catch=(_TrialRuntimeError,),
            callbacks=[_on_trial_end],
        )
        # Optuna 5.1.0 GridSampler.after_trial (and custom samplers) call study.stop() on exhaustion;
        # break without relying on private study._stop_flag.
        if limit_error is not None or _is_grid_exhausted(ctx.study, ctx.grid_size):
            break
        if len(ctx.study.trials) - trials_before < remaining and (deadline is None or time.monotonic() < deadline):
            break

    return limit_error


def _open_summary_if_enabled(
    ctx: _StudyContext,
    optuna: Any,
    *,
    config: HpoConfig,
    deadline: float | None,
) -> tuple[ClearMLHpoSummary | None, str | None]:
    raw_summary_id = ctx.study.user_attrs.get("clearml_summary_task_id")
    existing_summary_id = (str(raw_summary_id).strip() or None) if raw_summary_id is not None else None
    if not (
        ctx.has_clearml
        and config.clearml.summary
        and ctx.clearml_project is not None
        and _has_work_to_run(ctx, optuna, deadline)
    ):
        return None, existing_summary_id
    summary = ClearMLHpoSummary(
        project_name=ctx.clearml_project,
        study_name=config.name,
        metric=config.objective.metric,
        direction=config.objective.direction,
        hpo_meta={
            "target_trials": ctx.target_trials,
            "sampler": config.sampler.target,
            "pruner": _format_pruner_name(config.pruner),
            "keep_checkpoints": config.keep_checkpoints,
        },
        output_uri=ctx.clearml_output_uri,
    )
    opened_id = summary.open(existing_task_id=existing_summary_id)
    if opened_id is not None:
        ctx.study.set_user_attr("clearml_summary_task_id", opened_id)
    return summary, existing_summary_id


def _finish_summary(
    summary: ClearMLHpoSummary,
    ctx: _StudyContext,
    optuna: Any,
    *,
    config: HpoConfig,
    records: Sequence[TrialRecord] | None,
    table: Sequence[Sequence[Any]] | None,
    counts: Mapping[str, int] | None,
    best_trial: Any | None,
    needs_final_update: bool,
    updated_any: bool,
    interrupted: bool,
    had_primary_error: bool,
    limit_error: FrameworkError | None,
    finalize_error: Exception | None = None,
) -> str | None:
    try:
        if (
            records is not None
            and table is not None
            and counts is not None
            and (needs_final_update or summary.is_offline or not updated_any)
        ):
            try:
                final_snapshot = _build_summary_snapshot(
                    ctx,
                    optuna,
                    config=config,
                    records=records,
                    table=table,
                    counts=counts,
                    best_trial=best_trial,
                )
                summary.update(final_snapshot)
            except Exception as exc:
                log.warning("Failed to update ClearML HPO summary '%s': %s", config.name, exc)
    finally:
        finish_failed = not interrupted and (limit_error is not None or had_primary_error or finalize_error is not None)
        finish_aborted = "interrupted_by_user" if interrupted else None
        try:
            finished_id = summary.finish(failed=finish_failed, aborted_reason=finish_aborted)
        except Exception as exc:
            if not (had_primary_error or limit_error is not None or finalize_error is not None):
                raise
            log.warning(
                "Failed to finish ClearML HPO summary '%s' during error unwinding: %s",
                config.name,
                exc,
            )
            finished_id = None
    return finished_id


def _finalize_study_artifacts(
    ctx: _StudyContext,
    optuna: Any,
    *,
    config: HpoConfig,
    fixed_overrides: Sequence[str],
) -> tuple[list[TrialRecord] | None, list[list[Any]] | None, Any | None, dict[str, int] | None, Exception | None]:
    try:
        records, table, best_trial = _sync_study_artifacts(
            ctx.study,
            optuna,
            config=config,
            fixed_overrides=fixed_overrides,
            study_dir=ctx.study_dir,
            trials_csv=ctx.trials_csv,
            best_config_path=ctx.best_config_path,
        )
        counts = _count_trials(ctx.study, optuna)
    except Exception as exc:
        log.warning("Failed to finalize HPO study artifacts for '%s': %s", config.name, exc)
        return None, None, None, None, exc
    return records, table, best_trial, counts, None


def run_hpo(config: HpoConfig, *, catalog: ComponentCatalog | None = None) -> HpoResult:
    """Execute or resume a SQLite-backed Optuna hyperparameter optimization study.

    Args:
        config (HpoConfig): Validated HPO study configuration.
        catalog (ComponentCatalog | None): Optional component catalog; defaults to process builtins.

    Returns:
        :class:`HpoResult` containing artifact paths, trial records, counts, and best trial details.

    Raises:
        ConfigError: If validation fails, resume objective metadata conflicts, or a trial raises ``ConfigError``.
        FrameworkError: If consecutive failed trials reach ``config.max_consecutive_failures``.
    """
    resolved_catalog = validate_hpo(config, catalog=catalog)
    optuna = _import_optuna()
    fixed_overrides = [format_dotlist_override(key, value) for key, value in config.overrides.items()]
    ctx = _prepare_study(config, optuna, fixed_overrides)
    deadline = time.monotonic() + config.timeout_minutes * 60.0 if config.timeout_minutes is not None else None
    summary, existing_summary_id = _open_summary_if_enabled(ctx, optuna, config=config, deadline=deadline)

    needs_final_update = False
    updated_any = False

    def _on_trial_synced(
        records: list[TrialRecord],
        table: list[list[Any]],
        best_trial: Any | None,
    ) -> None:
        nonlocal needs_final_update, updated_any
        if summary is None:
            return
        counts = _count_trials(ctx.study, optuna)
        try:
            snapshot = _build_summary_snapshot(
                ctx,
                optuna,
                config=config,
                records=records,
                table=table,
                counts=counts,
                best_trial=best_trial,
            )
            summary.update(snapshot)
        except Exception as exc:
            needs_final_update = True
            log.warning("Failed to update ClearML HPO summary '%s': %s", config.name, exc)
        else:
            updated_any = True
            needs_final_update = False

    limit_error: FrameworkError | None = None
    interrupted = False
    had_primary_error = False
    final_summary_id: str | None = existing_summary_id
    try:
        limit_error = _run_study_loop(
            ctx,
            optuna,
            config=config,
            fixed_overrides=fixed_overrides,
            catalog=resolved_catalog,
            deadline=deadline,
            on_trial_synced=_on_trial_synced,
        )
    except KeyboardInterrupt:
        interrupted = True
        had_primary_error = True
        needs_final_update = True
        raise
    except BaseException:
        had_primary_error = True
        needs_final_update = True
        raise
    finally:
        records, table, best_trial, counts, finalize_error = _finalize_study_artifacts(
            ctx,
            optuna,
            config=config,
            fixed_overrides=fixed_overrides,
        )
        if summary is not None:
            final_summary_id = _finish_summary(
                summary,
                ctx,
                optuna,
                config=config,
                records=records,
                table=table,
                counts=counts,
                best_trial=best_trial,
                needs_final_update=needs_final_update,
                updated_any=updated_any,
                interrupted=interrupted,
                had_primary_error=had_primary_error,
                limit_error=limit_error,
                finalize_error=finalize_error,
            )
        if finalize_error is not None and not (had_primary_error or limit_error is not None):
            raise finalize_error

    if limit_error is not None:
        raise limit_error

    assert records is not None and counts is not None
    return HpoResult(
        study_dir=ctx.study_dir,
        study_db=ctx.study_db,
        trials_csv=ctx.trials_csv,
        best_config_path=ctx.best_config_path if best_trial is not None else None,
        best_trial_number=int(best_trial.number) if best_trial is not None else None,
        best_value=float(best_trial.value) if best_trial is not None and best_trial.value is not None else None,
        counts=counts,
        trials=records,
        summary_task_id=final_summary_id,
    )
