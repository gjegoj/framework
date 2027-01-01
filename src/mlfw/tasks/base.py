"""Framework-owned task extension point."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, DataError, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss, HierarchicalLoss, validate_supervised_loss
from mlfw.tasks._export import TaskPredict


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Unweighted task loss and extra scalars to log, such as individual loss terms."""

    loss: Tensor
    logs: dict[str, float | Tensor] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MetricInputs:
    """Prepared predictions, targets, and optional source row positions for one metric view.

    ``row_indices=None`` means the leading axis aligns 1-to-1 with ``0..len(batch) - 1``.
    """

    preds: Tensor
    target: Tensor
    row_indices: Tensor | None = None


@dataclass(frozen=True, slots=True)
class TaskExport:
    """Resolved export mode, optional postprocessor module, and manifest metadata for one task."""

    mode: str
    postprocess: nn.Module | None
    metadata: dict[str, Any] = field(default_factory=dict)


class Task(nn.Module, ABC):
    """Define the head output, training objective and predictions for one task.

    Implement ``output_info``, ``compute_loss`` and ``predict``. Use ``apply_loss`` inside ``compute_loss``
    to check the scalar result and log composite terms, and ``zero_loss`` when skipping a batch while
    keeping the autograd graph intact. Metrics use ``predict`` by default.
    Override ``_metric_inputs`` to derive a target without an encoder, align shapes or filter examples.
    Use ``_metric_kwargs`` for metric parameters.

    The builder passes ``target_info`` and supplies ``weight`` when explicitly named in the constructor
    or factory. In Python, call ``set_loss()`` for the default or ``set_loss(module)`` before training.
    Declare ``logit_mode`` for classification/segmentation tasks so losses, export metadata, and
    distillation share one source of truth. To customize export behavior, declare ``export_modes``
    (first entry is the default) and override ``_resolve_export``.

    Args:
        target_info (TargetInfo): Task name and metadata for the corresponding batch target, if present.
        weight (float): Nonnegative loss weight applied when summing tasks in multi-task runs. Defaults to ``1.0``.
    """

    metric_views: ClassVar[tuple[str, ...]] = ()
    """Additional metric views selectable by name; omitting ``view`` uses the task default."""

    logit_mode: ClassVar[Literal["binary", "multiclass", "multilabel"] | None] = None
    """Optional logit semantics shared by loss construction, export metadata, and distillation."""

    export_modes: ClassVar[tuple[str, ...]] = ("predict", "raw")
    """Supported ``tasks.<name>.export`` modes; the first entry is the default."""

    preview_kind: ClassVar[str | None] = None
    """Optional ``SampleGrid`` visualization family.

    Supported values are ``"classification"``, ``"binary_classification"``, ``"multilabel"``,
    ``"segmentation"``, ``"binary_segmentation"``, and ``"regression"`` (for example,
    ``BinnedRegressionTask`` uses ``"regression"``). Set to ``None`` to skip preview rendering.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "export_modes" in cls.__dict__:
            modes = cls.__dict__["export_modes"]
            if (
                not isinstance(modes, tuple)
                or not modes
                or not all(isinstance(mode, str) and mode.strip() for mode in modes)
                or len(set(modes)) != len(modes)
            ):
                raise ConfigError(
                    f"{cls.__name__}.export_modes must be a non-empty tuple of unique non-blank strings, "
                    f"got {modes!r}.",
                )

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__()
        if not isinstance(target_info, TargetInfo):
            raise ConfigError(f"Expected TargetInfo, got {type(target_info).__name__}.")
        self.target_info = target_info
        self.set_weight(weight)
        self.lr: float | None = None
        self.loss: nn.Module | None = None

    @property
    def name(self) -> str:
        """Key shared by the task, model output and any encoded target."""
        return self.target_info.name

    @property
    @abstractmethod
    def output_info(self) -> TensorInfo:
        """Layout and channel count required from the raw head output per image."""

    @abstractmethod
    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Prepare the loss inputs for this stage. The trainer applies the task weight."""

    @abstractmethod
    def predict(self, output: Tensor) -> Tensor:
        """Convert raw head outputs into user-facing predictions (probabilities, values, or embeddings)."""

    @classmethod
    def allowed_export_modes(cls) -> tuple[str, ...]:
        """Return valid export modes for ``cls``, putting ``'predict'`` first if a subclass overrides ``predict``."""
        owner = next(base for base in cls.__mro__ if issubclass(base, Task) and "export_modes" in base.__dict__)
        modes = owner.export_modes
        if cls.predict is not owner.predict and "predict" not in modes:
            return ("predict", *modes)
        return modes

    def resolve_export(self, mode: str | None = None) -> TaskExport:
        """Validate ``mode`` against ``allowed_export_modes()`` and return the resolved export bundle."""
        allowed = type(self).allowed_export_modes()
        resolved = allowed[0] if mode is None else mode
        if resolved not in allowed:
            raise ConfigError(
                f"tasks.{self.name}.export: {type(self).__name__} supports {list(allowed)}, got {resolved!r}."
            )
        return self._resolve_export(resolved)

    def _default_export_metadata(self) -> dict[str, Any]:
        """Build default manifest metadata from ``logit_mode`` and fitted class names."""
        metadata: dict[str, Any] = {}
        if self.logit_mode is not None:
            metadata["semantics"] = self.logit_mode
        if self.target_info.classes is not None:
            metadata["classes"] = list(self.target_info.classes)
        return metadata

    def _resolve_export(self, mode: str) -> TaskExport:
        """Override to supply built-in postprocessors and manifest metadata for custom ``export_modes``."""
        if mode == "raw":
            return TaskExport(mode=mode, postprocess=None, metadata=self._default_export_metadata())
        if mode == "predict":
            return TaskExport(mode=mode, postprocess=TaskPredict(self), metadata=self._default_export_metadata())
        raise ConfigError(f"tasks.{self.name}.export: {type(self).__name__} has no postprocessor for mode {mode!r}.")

    def default_loss(self) -> nn.Module:
        """Build a fresh default loss when the task has one."""
        raise ConfigError(f"{self._context} requires an explicit loss.")

    def loss_kwargs(self) -> dict[str, Any]:
        """Supply values for arguments accepted by the configured loss constructors.

        For a new required argument such as ``class_names``, return its value here
        and call ``catalog.registry(Category.LOSSES).add_injected_params("class_names")``
        so configuration validation can defer that argument until assembly.
        """
        kwargs: dict[str, Any] = {}
        if self.target_info.ignore_index is not None:
            kwargs["ignore_index"] = self.target_info.ignore_index
        if self.target_info.num_classes is not None:
            kwargs["num_classes"] = self.target_info.num_classes
        if self.logit_mode is not None:
            kwargs["mode"] = self.logit_mode
        if self.logit_mode == "multiclass" and self.target_info.classes is not None:
            kwargs["leaf_classes"] = list(self.target_info.classes)
        return kwargs

    def zero_loss(self, output: Tensor) -> TaskResult:
        """Return a zero loss preserving the computation graph for intentionally skipped batches."""
        self.require_loss()
        return TaskResult(loss=(output * 0.0).sum())

    def apply_loss(self, *inputs: Tensor | None) -> TaskResult:
        """Run the configured loss and return its scalar value and any unweighted component logs."""
        loss = self.require_loss()
        logs: dict[str, float | Tensor] = {}
        if isinstance(loss, (CompositeLoss, HierarchicalLoss)):
            if len(inputs) != 2 or not isinstance(inputs[0], Tensor) or not isinstance(inputs[1], Tensor):
                types = ", ".join(type(item).__name__ for item in inputs)
                raise ConfigError(
                    f"{self._context}: {type(loss).__name__} requires two tensors (output, target), got ({types})."
                )
            value, components = loss.forward_with_components(inputs[0], inputs[1])
            logs = dict(components)
        else:
            value = loss(*inputs)
        if not isinstance(value, Tensor) or value.ndim != 0:
            actual = f"shape {tuple(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
            raise ModelError(
                f"{self._context} loss ({type(loss).__name__}) must return a scalar (0D) tensor, got {actual}.",
            )
        return TaskResult(loss=value, logs=logs)

    def metric_kwargs(self, *, view: str | None = None) -> dict[str, Any]:
        """Return constructor arguments for metrics sharing the requested view."""
        self.validate_metric_view(view)
        return self._metric_kwargs(view=view)

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Override to supply metric parameters such as the number of classes."""
        return {}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> MetricInputs | None:
        """Return predictions, targets, and optional source row indices, or ``None`` to skip the update."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs:
            return None
        if self.target_info.has_target and self.name not in batch.targets:
            return None
        return self._metric_inputs(model_output, batch, stage, view=view)

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Override to align targets, filter examples, emit row indices, or provide an alternative view."""
        output = self._require_output(model_output, batch)
        target = self._require_target(batch)
        return MetricInputs(self.predict(output), target)

    def validate_metric_view(self, view: str | None) -> None:
        """Check that the task can supply a metric target and supports the requested view."""
        if (
            not self.target_info.has_target
            and type(self)._metric_inputs is Task._metric_inputs
            and type(self).metric_inputs is Task.metric_inputs
        ):
            raise ConfigError(f"{self._context}: metrics require a target_encoder or an override of _metric_inputs().")
        if view is None or view in self.metric_views:
            return
        if not self.metric_views:
            raise ConfigError(f"{self._context} declares no named metric views. Got view={view!r}.")
        raise ConfigError(f"{self._context} has no metric view {view!r}. Available views: {list(self.metric_views)}.")

    def set_weight(self, weight: float) -> None:
        """Validate and update the nonnegative task loss weight."""
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ConfigError(f"{self._context}: weight must be a finite nonnegative number, got {weight!r}.")
        self.weight = float(weight)

    def set_loss(self, loss: nn.Module | None = None) -> None:
        """Validate and install a loss before optimizer setup. Omit it to select the task default."""
        if loss is None:
            loss = self.default_loss()
        if not isinstance(loss, nn.Module):
            raise ConfigError(f"{self._context}: loss must be a torch.nn.Module, got {type(loss).__name__}.")
        self._validate_loss(loss)
        self.loss = loss

    def require_loss(self) -> nn.Module:
        """Return the configured loss or report an incomplete training setup."""
        loss = self.loss
        if loss is None:
            raise ConfigError(f"{self._context} requires set_loss() before training or compute_loss().")
        return loss

    @property
    def _context(self) -> str:
        """Concrete task class and configured name for error messages."""
        return f"{type(self).__name__} '{self.name}'"

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Accept one image per sample by default. Grouped tasks distinguish named inputs from repeated views."""
        if group_size != 1 or named:
            raise ConfigError(f"{self._context} does not support multiple model.inputs or repeated views.")

    def _validate_loss(self, loss: nn.Module) -> None:
        """Check compatibility before replacing the current loss."""
        validate_supervised_loss(
            loss,
            context=self._context,
            target_info=self.target_info,
            logit_mode=self.logit_mode,
        )

    def _require_output(self, model_output: ModelOutput, batch: Batch) -> Tensor:
        output = model_output.outputs.get(self.name)
        if not isinstance(output, Tensor):
            raise ModelError(f"{self._context}: missing model output tensor.")
        if not output.is_floating_point():
            raise ModelError(f"{self._context} requires floating-point output, got {output.dtype}.")
        if output.ndim == 0 or output.shape[0] != len(batch):
            raise ModelError(
                f"{self._context} expects output batch size {len(batch)}, got shape {tuple(output.shape)}."
            )
        return output

    def _require_target(self, batch: Batch) -> Tensor:
        target = batch.targets.get(self.name)
        if not isinstance(target, Tensor):
            raise DataError(f"{self._context}: missing target tensor in batch.")
        if target.ndim == 0 or target.shape[0] != len(batch):
            raise DataError(f"{self._context} expects target batch size {len(batch)}, got shape {tuple(target.shape)}.")
        return target
