"""ClearML experiment tracking via Task.init with explicit reporting."""

from __future__ import annotations

import io
import logging
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mlfw.core import ArtifactKind, ConfigError, Curve, ExperimentTracker, FrameworkError, Matrix, Stage
from mlfw.tracking.registry import tracker_registry

if TYPE_CHECKING:
    from clearml import Task

log = logging.getLogger(__name__)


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
        self._media_destination_configured = False

    def start(self, config: Mapping[str, Any]) -> None:
        """Initialize a new ClearML task without changing the seed or patching ML frameworks."""
        try:
            from clearml import Task
        except ImportError as exc:
            raise ConfigError(
                "Install the 'clearml' extra (e.g. `uv sync --extra clearml` or `pip install 'mlfw[clearml]'`) "
                "to enable ClearML tracking."
            ) from exc

        if Task.current_task() is not None:
            raise ConfigError(
                "ClearML already has an active task in this process; only one ClearML destination can run at a time."
            )
        Task.set_random_seed(None)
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
        task: Task = Task.init(**init_kwargs)
        self._task = task
        self._media_destination_configured = False
        parameters = {key: value for key, value in config.items() if value is not None and value != {}}
        if parameters:
            task.set_parameters_as_dict(parameters)
        if not Task.is_offline():
            # ClearML edits parameters with raise_on_errors=False and updates the local cache regardless.
            expected = task.get_parameters()
            if expected:
                remote: Task = Task.get_task(task_id=task.id)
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
        self._media_destination_configured = False
        if task is None:
            return
        try:
            task.flush(wait_for_uploads=True)
            if failed:
                task.mark_failed(ignore_errors=False)
            else:
                task.mark_completed(ignore_errors=False)
        finally:
            task.close()
