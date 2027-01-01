"""ClearML experiment tracking via Task.init with explicit reporting."""

from __future__ import annotations

import io
import json
import logging
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mlfw.core import ArtifactKind, ConfigError, Curve, ExperimentTracker, FrameworkError, Matrix, Stage
from mlfw.tracking.registry import tracker_registry

if TYPE_CHECKING:
    from clearml import Task

log = logging.getLogger(__name__)


def _import_clearml_task() -> type[Task]:
    try:
        from clearml import Task
    except ImportError as exc:
        raise ConfigError(
            "Install the 'clearml' extra (e.g. `uv sync --extra clearml` or `pip install 'mlfw[clearml]'`) "
            "to enable ClearML tracking."
        ) from exc
    return Task


@tracker_registry.register("clearml")
class ClearMLTracker(ExperimentTracker):
    """Report one local experiment to a new ClearML task.

    Args:
        project_name (str): Destination project in ClearML.
        task_name (str): Display name for the run.
        tags (Sequence[str | int | float | None]): Optional labels for filtering experiments; ``None`` and blank
            strings (e.g. from ``${oc.select:...,null}``) are ignored, numeric scalars (e.g. ``training.precision=32``)
            are converted to strings, and duplicates are removed preserving order.
        upload_exports (bool): Upload ``model.json`` and exported model artifacts. Defaults to ``True``.
        upload_checkpoints (bool): Upload the best training checkpoint (``best.ckpt``). Defaults to ``False``.
        output_uri (str | bool | None): Optional ClearML storage URI (e.g. ``"s3://..."`` or ``True`` for fileserver).
            ``None`` uses the default configured in ``clearml.conf``.
    """

    def __init__(
        self,
        project_name: str,
        task_name: str,
        tags: Sequence[str | int | float | None] = (),
        *,
        upload_exports: bool = True,
        upload_checkpoints: bool = False,
        output_uri: str | bool | None = None,
    ) -> None:
        for key, value in (("project_name", project_name), ("task_name", task_name)):
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"ClearML {key} must be a nonblank string, got {value!r}.")
        if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes, bytearray)):
            raise ConfigError(f"ClearML tags must be a sequence of strings, numbers, or None, got {tags!r}.")
        normalized_tags: list[str] = []
        for tag in tags:
            if tag is None:
                continue
            if isinstance(tag, str):
                cleaned = tag.strip()
                if cleaned:
                    normalized_tags.append(cleaned)
            elif isinstance(tag, (int, float)) and not isinstance(tag, bool) and math.isfinite(tag):
                normalized_tags.append(str(tag))
            else:
                raise ConfigError(f"ClearML tags must be a sequence of strings, numbers, or None, got {tags!r}.")
        if not isinstance(upload_exports, bool):
            raise ConfigError(f"ClearML upload_exports must be a bool, got {upload_exports!r}.")
        if not isinstance(upload_checkpoints, bool):
            raise ConfigError(f"ClearML upload_checkpoints must be a bool, got {upload_checkpoints!r}.")
        if (
            output_uri is not None
            and not isinstance(output_uri, bool)
            and (not isinstance(output_uri, str) or not output_uri.strip())
        ):
            raise ConfigError(
                f"ClearML output_uri must be a nonblank URI string, bool, or None, got {output_uri!r}.",
            )
        self.project_name = project_name
        self.task_name = task_name
        self.tags = list(dict.fromkeys(normalized_tags))
        self.upload_exports = upload_exports
        self.upload_checkpoints = upload_checkpoints
        self.output_uri = output_uri
        self._task: Task | None = None
        self._last_task_id: str | None = None
        self._aborted_reason: str | None = None
        self._aborted_tag: str | None = None
        self._media_destination_configured = False

    @property
    def last_task_id(self) -> str | None:
        """ID of the most recently started ClearML task, preserved after ``finish()``."""
        return self._last_task_id

    def start(self, config: Mapping[str, Any]) -> None:
        """Initialize a new ClearML task without changing the seed or patching ML frameworks."""
        task_cls = _import_clearml_task()

        if task_cls.current_task() is not None:
            raise ConfigError(
                "ClearML already has an active task in this process; only one ClearML destination can run at a time."
            )
        task_cls.set_random_seed(None)
        init_kwargs: dict[str, Any] = {
            "project_name": self.project_name,
            "task_name": self.task_name,
            "tags": self.tags or None,
            "reuse_last_task_id": False,
            "auto_connect_frameworks": False,
            "auto_connect_arg_parser": False,
            "auto_resource_monitoring": True,
            "auto_connect_streams": True,
        }
        if self.output_uri is not None:
            init_kwargs["output_uri"] = self.output_uri
        task: Task = task_cls.init(**init_kwargs)
        self._task = task
        self._last_task_id = str(task.id)
        self._aborted_reason = None
        self._aborted_tag = None
        self._media_destination_configured = False
        parameters = {key: value for key, value in config.items() if value is not None and value != {}}
        if parameters:
            task.set_parameters_as_dict(parameters)
        if not task_cls.is_offline():
            # ClearML edits parameters with raise_on_errors=False and updates the local cache regardless.
            expected = task.get_parameters()
            if expected:
                remote: Task = task_cls.get_task(task_id=task.id)
                stored = remote.get_parameters()
                if not stored or not expected.items() <= stored.items():
                    raise FrameworkError(f"ClearML configuration verification failed for task {task.id}.")
        if sys.argv and sys.argv[0]:
            command = shlex.join((Path(sys.argv[0]).name or sys.argv[0], *sys.argv[1:]))
            task.set_user_properties(command=command)
        log.info("ClearML task %s: %s", task.id, task.get_output_log_web_page())

    @property
    def _active_task(self) -> Task:
        if self._task is None:
            raise FrameworkError("Start the ClearML tracker before reporting.")
        return self._task

    def log_extra_params(self, section: str, params: Mapping[str, Any]) -> None:
        """Attach an additional parameter section to the active ClearML task.

        Args:
            section (str): Nonblank top-level parameter section name.
            params (Mapping[str, Any]): Key-value mapping stored under ``section``; empty mappings are ignored.
        """
        if not isinstance(section, str) or not section.strip():
            raise ConfigError(f"ClearML parameter section must be a nonblank string, got {section!r}.")
        task = self._active_task
        if params:
            task.set_parameters_as_dict({section: dict(params)})

    def mark_aborted(self, reason: str, *, tag: str | None = "pruned") -> None:
        """Mark the active task as aborted so ``finish(failed=False)`` stops it with ``reason``.

        Args:
            reason (str): Status message forwarded to ``Task.mark_stopped``.
            tag (str | None): Optional tag added before flushing; ``None`` or blank strings are skipped.
        """
        self._aborted_reason = reason
        self._aborted_tag = tag.strip() if isinstance(tag, str) and tag.strip() else None

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        """Group stages or class names while keeping the full measurement path."""
        if not math.isfinite(value):
            log.warning("ClearML task %s skipped %s=%s at step %d", self._active_task.id, key, value, step)
            return
        stage, separator, path = key.partition("/")
        if class_series is not None:
            title, series = class_series
        elif separator and stage in Stage:
            title, series = path, stage
        elif separator and stage.startswith("lr") and not path.endswith(("-momentum", "-weight_decay")):
            title, series = stage, path
        else:
            title, series = key, "value"
        self._active_task.get_logger().report_scalar(title=title, series=series, value=value, iteration=step)

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        """Render paired coordinates in the supplied order."""
        points = torch.stack((curve.x.detach().cpu(), curve.y.detach().cpu()), dim=1)
        if points.dtype == torch.bfloat16:
            points = points.float()
        self._active_task.get_logger().report_scatter2d(
            title=title,
            series=series,
            scatter=points.numpy(),
            iteration=step,
            xaxis=curve.xaxis,
            yaxis=curve.yaxis,
            mode="lines",
        )

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        """Keep row zero at the top and preserve independent column and row labels."""
        values = matrix.values.detach().cpu()
        extra_layout = {"texttemplate": "%{z:.3f}"} if values.is_floating_point() else None
        if values.dtype == torch.bfloat16:
            values = values.float()
        self._active_task.get_logger().report_confusion_matrix(
            title=title,
            series="value",
            matrix=values.numpy(),
            iteration=step,
            xaxis=matrix.xaxis,
            yaxis=matrix.yaxis,
            yaxis_reversed=True,
            xlabels=list(matrix.xlabels) if matrix.xlabels else None,
            ylabels=list(matrix.ylabels) if matrix.ylabels else None,
            extra_layout=extra_layout,
        )

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        """Upload a self-contained HTML report as media so ClearML renders it inline in Debug Samples."""
        logger = self._active_task.get_logger()
        if not self._media_destination_configured and isinstance(self.output_uri, str):
            from clearml import Task

            if not Task.is_offline():
                logger.set_default_upload_destination(self.output_uri)
            self._media_destination_configured = True
        logger.report_media(
            title=title,
            series=series,
            iteration=step,
            stream=io.StringIO(html),
            file_extension="html",
        )

    def log_summary(self, metrics: Mapping[str, float]) -> None:
        """Report run-level headline metrics as ClearML single values for experiment comparison."""
        task = self._active_task
        logger = task.get_logger()
        for name, value in metrics.items():
            if not math.isfinite(value):
                log.warning("ClearML task %s skipped summary %s=%s", task.id, name, value)
                continue
            logger.report_single_value(name=name, value=value)

    def log_artifact(
        self,
        path: Path,
        *,
        sidecars: Sequence[Path] = (),
        kind: ArtifactKind | str = ArtifactKind.ARTIFACT,
    ) -> None:
        """Upload a run file and its sidecars as ClearML task artifacts.

        Disabled kinds are skipped. Failed uploads raise so the caller can warn and keep local files intact.
        """
        if kind == ArtifactKind.EXPORT and not self.upload_exports:
            return
        if kind == ArtifactKind.CHECKPOINT and not self.upload_checkpoints:
            return

        task = self._active_task
        if kind == ArtifactKind.CONFIG:
            task.connect_configuration(path, name=path.name)
        for file_path in (path, *sidecars):
            if not task.upload_artifact(name=file_path.name, artifact_object=file_path, wait_on_upload=True):
                raise FrameworkError(f"ClearML task {task.id} declined upload of '{file_path.name}'.")
            log.info("Uploaded '%s' to ClearML task %s.", file_path.name, task.id)

    def finish(self, *, failed: bool) -> None:
        """Drain outstanding events and close even if a status update fails."""
        task, self._task = self._task, None
        aborted_reason, self._aborted_reason = self._aborted_reason, None
        aborted_tag, self._aborted_tag = self._aborted_tag, None
        self._media_destination_configured = False
        if task is None:
            return
        mark_aborted_after_close = not failed and aborted_reason is not None
        try:
            if mark_aborted_after_close:
                if aborted_tag is not None:
                    task.add_tags([aborted_tag])
                task.flush(wait_for_uploads=True)
            else:
                task.flush(wait_for_uploads=True)
                if failed:
                    task.mark_failed(ignore_errors=False)
                else:
                    task.mark_completed(ignore_errors=False)
        finally:
            task.close()
        if mark_aborted_after_close:
            # ClearML's task.close() resets status to "completed", so apply stopped afterwards.
            task.mark_stopped(force=True, status_message=aborted_reason)


def _flatten_params(mapping: Mapping[str, Any], *, prefix: str) -> dict[str, Any]:
    """Flatten a nested mapping into ClearML slash-separated parameter keys."""
    flat: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = f"{prefix}{raw_key}"
        if isinstance(value, Mapping):
            nested = _flatten_params(value, prefix=f"{key}/")
            if nested:
                flat.update(nested)
            else:
                flat[key] = json.dumps({})
        elif value is None:
            flat[key] = ""
        elif isinstance(value, (list, tuple)):
            flat[key] = json.dumps(value, default=str)
        else:
            flat[key] = value
    return flat


def _read_reported_trials(task: Task) -> set[int]:
    """Read already-reported objective trial iterations from an existing ClearML task."""
    try:
        scalars = task.get_reported_scalars()
        if not isinstance(scalars, Mapping):
            return set()
        xs = scalars.get("objective", {}).get("trial", {}).get("x", ())
        return {int(x) for x in xs}
    except Exception as exc:
        log.warning("Could not read reported scalars for ClearML task %s: %s", task.id, exc)
        return set()


@dataclass(frozen=True, slots=True)
class ClearMLHpoSnapshot:
    """Immutable snapshot of HPO study progress reported to ClearML.

    Args:
        trials_table (Sequence[Sequence[Any]]): Plain nested sequences for the summary trials table.
        objective_history (Sequence[tuple[int, float, float]]): ``(trial_number, value, best_so_far)`` entries.
        best_params (Mapping[str, Any] | None): Best trial parameter mapping, if any.
        best_objective (float | None): Best objective value, if any.
        best_trial_number (int | None): Index of the best trial, if any.
        counts (Mapping[str, int]): Trial counts keyed by ``"complete"``, ``"pruned"``, and ``"failed"``.
        param_importances (Mapping[str, float] | None): Optional parameter importance scores.
        best_config_path (Path | None): Optional path to the best trial YAML config file.
        trials_csv_path (Path | None): Optional path to the exported trials CSV file.
    """

    trials_table: Sequence[Sequence[Any]]
    objective_history: Sequence[tuple[int, float, float]]
    best_params: Mapping[str, Any] | None
    best_objective: float | None
    best_trial_number: int | None
    counts: Mapping[str, int]
    param_importances: Mapping[str, float] | None = None
    best_config_path: Path | None = None
    trials_csv_path: Path | None = None


class ClearMLHpoSummary:
    """Maintain a live ClearML optimizer summary task across an HPO study.

    In online mode, ``open()`` creates or reuses a standalone ClearML task via ``Task.create`` /
    ``Task.get_task`` so individual trial ``Task.init`` calls remain isolated, and ``update()``
    pushes incremental objective scalars, refreshed summary tables, wholesale-replaced ``best/*``
    parameters, and artifacts. In offline mode, updates are buffered and published once on
    ``finish()`` via ``Task.init``.

    Args:
        project_name (str): Destination ClearML project.
        study_name (str): HPO study identifier used in the task name and tags.
        metric (str): Optimized metric name.
        direction (str): Optimization direction (e.g. ``"minimize"`` or ``"maximize"``).
        hpo_meta (Mapping[str, Any]): Additional study metadata stored under the ``hpo`` parameter section.
        output_uri (str | bool | None): Optional ClearML storage URI override.
    """

    def __init__(
        self,
        *,
        project_name: str,
        study_name: str,
        metric: str,
        direction: str,
        hpo_meta: Mapping[str, Any],
        output_uri: str | bool | None = None,
    ) -> None:
        for key, value in (
            ("project_name", project_name),
            ("study_name", study_name),
            ("metric", metric),
            ("direction", direction),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"ClearML HPO summary {key} must be a nonblank string, got {value!r}.")
        if (
            output_uri is not None
            and not isinstance(output_uri, bool)
            and (not isinstance(output_uri, str) or not output_uri.strip())
        ):
            raise ConfigError(
                f"ClearML output_uri must be a nonblank URI string, bool, or None, got {output_uri!r}.",
            )
        self.project_name = project_name
        self.study_name = study_name
        self.metric = metric
        self.direction = direction
        self.output_uri = output_uri
        self._hpo_params: dict[str, Any] = {
            **dict(hpo_meta),
            "study_name": study_name,
            "metric": metric,
            "direction": direction,
        }
        self._task: Task | None = None
        self._task_id: str | None = None
        self._offline_mode: bool = False
        self._reported_trials: set[int] = set()
        self._last_uploaded_best_trial: int | None = None
        self._last_snapshot: ClearMLHpoSnapshot | None = None

    @property
    def is_offline(self) -> bool:
        """Whether the most recent ``open()`` call entered ClearML offline mode."""
        return self._offline_mode

    @property
    def task_id(self) -> str | None:
        """ID of the active or most recently opened ClearML summary task."""
        return self._task_id

    def open(self, *, existing_task_id: str | None = None) -> str | None:
        """Open a live summary task or enter offline deferred-publish mode.

        Args:
            existing_task_id (str | None): Optional ClearML task ID to reuse when resuming a study.

        Returns:
            str | None: Opened summary task ID, or ``None`` in ClearML offline mode.
        """
        task_cls = _import_clearml_task()
        if task_cls.is_offline():
            self._offline_mode = True
            self._task = None
            self._task_id = None
            self._reported_trials = set()
            self._last_uploaded_best_trial = None
            return None

        self._offline_mode = False
        task: Task | None = None
        if existing_task_id:
            try:
                candidate: Task = task_cls.get_task(task_id=existing_task_id)
                if candidate.get_archived():
                    log.warning(
                        "ClearML summary task %s is archived; creating a new task for study '%s'.",
                        existing_task_id,
                        self.study_name,
                    )
                else:
                    task = candidate
                    self._reported_trials = _read_reported_trials(task)
                    self._last_uploaded_best_trial = None
            except Exception as exc:
                log.warning(
                    "Could not reuse ClearML summary task %s (%s); creating a new task for study '%s'.",
                    existing_task_id,
                    exc,
                    self.study_name,
                )

        if task is None:
            create_kwargs: dict[str, Any] = {
                "project_name": self.project_name,
                "task_name": f"{self.study_name}-summary",
                "task_type": task_cls.TaskTypes.optimizer,
                "detect_repository": False,
                "add_task_init_call": False,
                "packages": False,
            }
            task = task_cls.create(**create_kwargs)
            if self.output_uri is not None:
                # ClearML 2.4 types output_uri's getter as str and setter as str | bool, which mypy narrows to Never.
                task_handle: Any = task
                task_handle.output_uri = self.output_uri
            task.add_tags(["hpo", f"study:{self.study_name}", "summary"])
            task.set_parameters_as_dict({"hpo": self._hpo_params})
            self._reported_trials = set()
            self._last_uploaded_best_trial = None

        task.mark_started(force=True)
        self._task = task
        self._task_id = str(task.id)
        return self._task_id

    def update(self, snapshot: ClearMLHpoSnapshot) -> None:
        """Record the latest study snapshot and publish it immediately when online.

        Tracking cursors (``_reported_trials`` and ``_last_uploaded_best_trial``) advance only after
        ``task.flush(wait_for_uploads=True)`` succeeds so transient failures are retried on the next call.

        Args:
            snapshot (ClearMLHpoSnapshot): Current study state to report.
        """
        self._last_snapshot = snapshot
        if self._offline_mode or self._task is None:
            return
        task = self._task
        newly_reported, uploaded_best_trial = self._report_snapshot(task, snapshot)
        task.flush(wait_for_uploads=True)
        self._reported_trials.update(newly_reported)
        if uploaded_best_trial is not None:
            self._last_uploaded_best_trial = uploaded_best_trial

    def finish(self, *, failed: bool = False, aborted_reason: str | None = None) -> str | None:
        """Flush, close, and apply final status to the summary task (idempotent).

        Args:
            failed (bool): When ``True``, mark the task failed (takes precedence over ``aborted_reason``).
            aborted_reason (str | None): When set and ``failed`` is ``False``, stop the task with this message.

        Returns:
            str | None: Summary task ID if one was opened, otherwise ``None``.
        """
        if self._task is not None:
            task, self._task = self._task, None
            self._finish_task(task, failed=failed, aborted_reason=aborted_reason)
            return self._task_id

        if self._offline_mode and self._last_snapshot is not None:
            task_cls = _import_clearml_task()
            if task_cls.current_task() is not None:
                raise ConfigError(
                    "ClearML already has an active task in this process; "
                    "only one ClearML destination can run at a time."
                )
            snapshot, self._last_snapshot = self._last_snapshot, None
            task_cls.set_random_seed(None)
            init_kwargs: dict[str, Any] = {
                "project_name": self.project_name,
                "task_name": f"{self.study_name}-summary",
                "task_type": task_cls.TaskTypes.optimizer,
                "tags": ["hpo", f"study:{self.study_name}", "summary"],
                "reuse_last_task_id": False,
                "auto_connect_frameworks": False,
                "auto_connect_arg_parser": False,
                "auto_resource_monitoring": False,
                "auto_connect_streams": True,
            }
            if self.output_uri is not None:
                init_kwargs["output_uri"] = self.output_uri
            offline_task: Task = task_cls.init(**init_kwargs)
            self._task_id = str(offline_task.id)
            self._reported_trials = set()
            self._last_uploaded_best_trial = None
            report_failed = failed
            try:
                newly_reported, uploaded_best_trial = self._report_snapshot(offline_task, snapshot)
                self._reported_trials.update(newly_reported)
                if uploaded_best_trial is not None:
                    self._last_uploaded_best_trial = uploaded_best_trial
            except BaseException:
                report_failed = True
                raise
            finally:
                self._finish_task(offline_task, failed=report_failed, aborted_reason=aborted_reason)
            return self._task_id

        return self._task_id

    def _report_objective_history(
        self,
        logger: Any,
        objective_history: Sequence[tuple[int, float, float]],
    ) -> set[int]:
        newly_reported: set[int] = set()
        for trial_num, val, best_so_far in objective_history:
            if trial_num in self._reported_trials:
                continue
            reported_any = False
            if math.isfinite(val):
                logger.report_scalar(title="objective", series="trial", value=val, iteration=trial_num)
                reported_any = True
            if math.isfinite(best_so_far):
                logger.report_scalar(title="objective", series="best", value=best_so_far, iteration=trial_num)
                reported_any = True
            if reported_any:
                newly_reported.add(trial_num)
        return newly_reported

    def _report_snapshot(self, task: Task, snapshot: ClearMLHpoSnapshot) -> tuple[set[int], int | None]:
        logger = task.get_logger()
        newly_reported = self._report_objective_history(logger, snapshot.objective_history)

        if snapshot.trials_table:
            logger.report_table(
                title="trials",
                series="summary",
                iteration=0,
                table_plot=[list(row) for row in snapshot.trials_table],
            )
        if snapshot.param_importances:
            items = [(name, float(score)) for name, score in snapshot.param_importances.items() if math.isfinite(score)]
            if items:
                logger.report_histogram(
                    title="param_importance",
                    series="importance",
                    iteration=0,
                    values=[score for _, score in items],
                    xlabels=[name for name, _ in items],
                    xaxis="Parameter",
                    yaxis="Importance",
                )

        if snapshot.best_objective is not None and math.isfinite(snapshot.best_objective):
            logger.report_single_value(name="best_objective", value=snapshot.best_objective)
        if snapshot.best_trial_number is not None:
            logger.report_single_value(name="best_trial", value=snapshot.best_trial_number)
        for key in ("complete", "pruned", "failed"):
            logger.report_single_value(name=f"n_{key}", value=int(snapshot.counts.get(key, 0)))

        raw_params = task.get_parameters()
        current = {k: v for k, v in (dict(raw_params) if raw_params else {}).items() if not k.startswith("best/")}
        current.update(_flatten_params(self._hpo_params, prefix="hpo/"))
        if snapshot.best_params:
            current.update(_flatten_params(snapshot.best_params, prefix="best/"))
        task.set_parameters(current)

        if snapshot.trials_csv_path is not None and snapshot.trials_csv_path.exists():
            self._upload_file(task, snapshot.trials_csv_path)

        uploaded_best_trial: int | None = None
        if (
            snapshot.best_trial_number is not None
            and snapshot.best_trial_number != self._last_uploaded_best_trial
            and snapshot.best_config_path is not None
            and snapshot.best_config_path.exists()
        ):
            self._upload_file(task, snapshot.best_config_path)
            uploaded_best_trial = snapshot.best_trial_number

        return newly_reported, uploaded_best_trial

    @staticmethod
    def _upload_file(task: Task, file_path: Path) -> None:
        task.connect_configuration(file_path, name=file_path.name)
        if not task.upload_artifact(name=file_path.name, artifact_object=file_path, wait_on_upload=True):
            raise FrameworkError(f"ClearML task {task.id} declined upload of '{file_path.name}'.")

    @staticmethod
    def _finish_task(task: Task, *, failed: bool, aborted_reason: str | None) -> None:
        try:
            task.flush(wait_for_uploads=True)
        finally:
            task.close()
        if failed:
            task.mark_failed(ignore_errors=False)
        elif aborted_reason is not None:
            task.mark_stopped(force=True, status_message=aborted_reason)
        else:
            task.mark_completed(ignore_errors=False)
