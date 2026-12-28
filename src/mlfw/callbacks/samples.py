"""Callback rendering sampled predictions to self-contained HTML reports via mlviz."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, override

import lightning
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from mlfw.callbacks.registry import callback_registry
from mlfw.core import Batch, ConfigError, HtmlTracker, ModelOutput, Stage
from mlviz import (
    DEFAULT_IMAGE_FORMAT,
    DEFAULT_IMAGE_QUALITY,
    DEFAULT_MAX_SIDE,
    Classification,
    Classifications,
    Dataset,
    FieldSchema,
    Image,
    ImageFormat,
    Label,
    Regression,
    Sample,
    Scalar,
    Segmentation,
    render_html,
)

log = logging.getLogger(__name__)

_IMAGE_FORMATS = ("webp", "jpeg", "png")

type PreviewKind = Literal[
    "classification",
    "binary_classification",
    "multilabel",
    "segmentation",
    "binary_segmentation",
    "regression",
]


@dataclass(frozen=True, slots=True)
class TaskPreview:
    """Framework-neutral projection facts describing how to visualize one task.

    Args:
        name (str): Task key matching ``ModelOutput.outputs`` and ``Batch.targets``.
        kind (PreviewKind): Visualization family determining label conversion and per-sample metric.
        predict (Callable[[Tensor], Tensor]): Task ``predict()`` method converting raw outputs to probabilities/values.
        classes (tuple[str, ...]): Ordered class vocabulary for categorical and segmentation tasks.
        ignore_index (int | None): Optional sentinel target index excluded from GT display and scoring.
        has_target (bool): Whether ``Batch.targets`` supplies ground truth for this task.
        threshold (float): Decision threshold for binary and multilabel predictions.
    """

    name: str
    kind: PreviewKind
    predict: Callable[[Tensor], Tensor]
    classes: tuple[str, ...] = ()
    ignore_index: int | None = None
    has_target: bool = True
    threshold: float = 0.5


@dataclass(frozen=True, slots=True)
class ImageNormalization:
    """Channel statistics used to undo input normalization for human-readable display."""

    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _CapturedTask:
    values: np.ndarray
    finite: np.ndarray


@callback_registry.register("samples")
class SampleGrid(Callback):
    """Render one fixed batch per stage as an interactive HTML page delivered to ``HtmlTracker`` destinations.

    Captures detached CPU prediction slices via a one-shot forward hook on ``pl_module.model`` so
    ``TrainingModule`` stays unaware of visualization and no autograd graph is retained during backward.
    Separate self-contained HTML reports are logged per stage (``train``, ``val``, ``test`` by default)
    under ``f"{title}/{stage}"`` with ``step=trainer.current_epoch`` so tracker panels group each stage
    into its own tab and index iterations by epoch.
    Errors during rendering or upload warn once and never interrupt training.

    Args:
        num_images (int): Maximum number of samples drawn from the selected batch. Defaults to ``8``.
        every_n_epochs (int): Render cadence in epochs of each stage (``test`` always renders). Defaults to ``5``.
        batch_index (int | Literal['random']): Zero-based batch index within the epoch, or ``"random"`` to pick a
            different batch per epoch deterministically from ``run.seed`` using an isolated RNG. Defaults to ``0``.
        stages (Sequence[str]): Stages to visualize. Defaults to ``(train, val, test)``.
        title (str): Report title used for tracker grouping. Defaults to ``"samples"``.
        max_side (int | None): Longest-edge cap applied identically to images and mask overlays.
            Images already smaller than ``max_side`` are never upscaled. Defaults to ``512``.
        image_format (ImageFormat): Photo encoding format (``"webp"``, ``"jpeg"``, or ``"png"``).
        image_quality (int): Compression quality in ``[1, 100]`` for lossy formats.
    """

    def __init__(
        self,
        num_images: int = 8,
        every_n_epochs: int = 5,
        batch_index: int | Literal["random"] = 0,
        stages: Sequence[str] = tuple(Stage),
        title: str = "samples",
        *,
        max_side: int | None = DEFAULT_MAX_SIDE,
        image_format: ImageFormat = DEFAULT_IMAGE_FORMAT,
        image_quality: int = DEFAULT_IMAGE_QUALITY,
    ) -> None:
        super().__init__()
        if isinstance(num_images, bool) or not isinstance(num_images, int) or num_images < 1:
            raise ConfigError(f"samples.num_images must be a positive int, got {num_images!r}.")
        if isinstance(every_n_epochs, bool) or not isinstance(every_n_epochs, int) or every_n_epochs < 1:
            raise ConfigError(f"samples.every_n_epochs must be a positive int, got {every_n_epochs!r}.")
        valid_batch_index = batch_index == "random" or (
            isinstance(batch_index, int) and not isinstance(batch_index, bool) and batch_index >= 0
        )
        if not valid_batch_index:
            raise ConfigError(f"samples.batch_index must be a nonnegative int or 'random', got {batch_index!r}.")
        if not isinstance(title, str) or not title.strip():
            raise ConfigError(f"samples.title must be a nonblank string, got {title!r}.")
        if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1):
            raise ConfigError(f"samples.max_side must be a positive int or None, got {max_side!r}.")
        if image_format not in _IMAGE_FORMATS:
            raise ConfigError(f"samples.image_format must be one of {_IMAGE_FORMATS}, got {image_format!r}.")
        if isinstance(image_quality, bool) or not isinstance(image_quality, int) or not (1 <= image_quality <= 100):
            raise ConfigError(f"samples.image_quality must be an int in [1, 100], got {image_quality!r}.")

        self._stages = _parse_stages(stages)
        self._num_images = num_images
        self._every_n_epochs = every_n_epochs
        self._batch_index = batch_index
        self._title = title.strip()
        self._max_side = max_side
        self._image_format = image_format
        self._image_quality = image_quality

        self._image_input: str | None = None
        self._source_resolvers: dict[Stage, Callable[[int], str | None]] = {}
        self._source_meta_key: str | None = None
        self._normalizations: dict[Stage, ImageNormalization] = {}
        self._tasks: tuple[TaskPreview, ...] = ()
        self._skipped_tasks: tuple[str, ...] = ()
        self._stage_epochs: dict[Stage, int] = dict.fromkeys(self._stages, 0)
        self._seed: int = 0
        self._state_name: str | None = None
        self._active_batch_index: dict[Stage, int] = {}
        self._warned: set[str] = set()
        self._hook_handle: RemovableHandle | None = None
        self._captured_predictions: dict[str, _CapturedTask] | None = None

    @property
    @override
    def state_key(self) -> str:
        """Keep per-stage epoch counters isolated when multiple ``SampleGrid`` callbacks are configured."""
        if self._state_name is not None:
            return f"{type(self).__qualname__}[name={self._state_name}]"
        return super().state_key

    @override
    def state_dict(self) -> dict[str, Any]:
        return {"stage_epochs": {stage.value: count for stage, count in self._stage_epochs.items()}}

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved = state_dict.get("stage_epochs")
        if not isinstance(saved, Mapping):
            return
        for stage in self._stages:
            value = saved.get(stage.value)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self._stage_epochs[stage] = value

    def attach(
        self,
        *,
        image_input: str | None,
        source_resolvers: Mapping[Stage, Callable[[int], str | None]] | None = None,
        source_meta_key: str | None = None,
        normalizations: Mapping[Stage, ImageNormalization] | None = None,
        tasks: Sequence[TaskPreview] = (),
        skipped_tasks: Sequence[str] = (),
        seed: int = 0,
        state_name: str | None = None,
    ) -> None:
        """Wire resolved dataset metadata and task previews from the pipeline."""
        self._image_input = image_input
        self._source_resolvers = dict(source_resolvers or {})
        self._source_meta_key = source_meta_key
        self._normalizations = dict(normalizations or {})
        self._tasks = tuple(tasks)
        self._skipped_tasks = tuple(skipped_tasks)
        self._seed = seed
        if state_name is not None:
            self._state_name = state_name
        if self._skipped_tasks:
            self._warn_once(
                "skipped_tasks",
                "SampleGrid skipped unsupported tasks: %s.",
                ", ".join(self._skipped_tasks),
            )

    def _warn_once(self, key: str, message: str, *args: object) -> None:
        if key in self._warned:
            return
        self._warned.add(key)
        log.warning(message, *args)

    def _clear_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._captured_predictions = None

    def _make_capture_hook(self, stage: Stage) -> Callable[[nn.Module, Any, Any], None]:
        def _hook(module: nn.Module, inputs: Any, output: Any) -> None:
            del module, inputs
            if self._hook_handle is not None:
                self._hook_handle.remove()
                self._hook_handle = None
            if not isinstance(output, ModelOutput):
                return
            try:
                captured: dict[str, _CapturedTask] = {}
                with torch.no_grad():
                    for task in self._tasks:
                        raw_out = output.outputs.get(task.name)
                        if raw_out is None:
                            continue
                        # Clone detached slice so in-place user predict() overrides cannot mutate training logits.
                        pred_tensor = task.predict(raw_out[: self._num_images].detach().clone()).detach()
                        finite_tensor = torch.isfinite(pred_tensor).reshape(pred_tensor.shape[0], -1).all(dim=1)
                        if task.kind == "segmentation" and pred_tensor.ndim >= 3:
                            values = pred_tensor.argmax(dim=1).cpu().numpy()
                        else:
                            values = pred_tensor.cpu().float().numpy()
                        captured[task.name] = _CapturedTask(values=values, finite=finite_tensor.cpu().numpy())
                self._captured_predictions = captured
            except Exception as exc:
                self._captured_predictions = None
                self._warn_once(f"capture:{stage}", "SampleGrid failed to capture %s outputs: %s", stage, exc)

        return _hook

    def _resolve_batch_index(self, trainer: lightning.Trainer, stage: Stage) -> int:
        if isinstance(self._batch_index, int):
            return self._batch_index
        total = _stage_num_batches(trainer, stage)
        if total is None or total <= 1:
            return 0
        return random.Random(f"{self._seed}:{stage}:{self._stage_epochs[stage]}").randrange(total)

    def _should_capture(self, trainer: lightning.Trainer, stage: Stage, batch_idx: int) -> bool:
        if trainer.global_rank != 0 or trainer.sanity_checking:
            return False
        if stage not in self._stages:
            return False
        default_index = 0 if self._batch_index == "random" else self._batch_index
        if batch_idx != self._active_batch_index.get(stage, default_index):
            return False
        if stage == Stage.TEST:
            return True
        epoch_count = self._stage_epochs[stage]
        return epoch_count > 0 and (epoch_count - 1) % self._every_n_epochs == 0

    def _on_epoch_start(self, trainer: lightning.Trainer, stage: Stage) -> None:
        if trainer.sanity_checking or stage not in self._stages:
            return
        self._stage_epochs[stage] += 1
        self._active_batch_index[stage] = self._resolve_batch_index(trainer, stage)

    def _on_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        stage: Stage,
        batch_idx: int,
    ) -> None:
        self._clear_hook()
        if not self._should_capture(trainer, stage, batch_idx) or not self._tasks:
            return
        model = getattr(pl_module, "model", None)
        if not isinstance(model, nn.Module):
            self._warn_once("missing_model", "SampleGrid requires pl_module.model to be an nn.Module.")
            return
        self._hook_handle = model.register_forward_hook(self._make_capture_hook(stage))

    def _on_batch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Any,
        stage: Stage,
        batch_idx: int,
    ) -> None:
        predictions = self._captured_predictions
        self._clear_hook()
        if predictions is None or not self._should_capture(trainer, stage, batch_idx):
            return
        if not isinstance(batch, Batch):
            self._warn_once("batch_type", "SampleGrid expected a Batch, got %s.", type(batch).__name__)
            return
        try:
            self._render_and_log(trainer, predictions, batch, stage)
        except Exception as exc:
            self._warn_once(f"render:{stage}", "SampleGrid failed on %s: %s", stage, exc)

    def _render_and_log(
        self,
        trainer: lightning.Trainer,
        predictions: Mapping[str, _CapturedTask],
        batch: Batch,
        stage: Stage,
    ) -> None:
        trackers = [logger for logger in trainer.loggers if isinstance(logger, HtmlTracker)]
        if not trackers:
            self._warn_once("no_html_tracker", "SampleGrid has no HtmlTracker destination; skipping upload.")
            return
        if self._image_input is None or self._image_input not in batch.inputs:
            self._warn_once("missing_image", "SampleGrid found no image input '%s' in batch.", self._image_input)
            return
        if not self._tasks:
            self._warn_once("no_tasks", "SampleGrid has no supported tasks to render.")
            return

        images = _extract_images(
            batch.inputs[self._image_input],
            max_count=self._num_images,
            normalization=self._normalizations.get(stage),
        )
        if not images:
            return
        count = len(images)
        image_locations = _extract_sources(batch, self._source_resolvers.get(stage), count)
        dataset = _build_dataset(
            name=f"{self._title} · {stage}",
            images=images,
            image_locations=image_locations,
            batch=batch,
            predictions=predictions,
            tasks=self._tasks,
            source_meta_key=self._source_meta_key,
        )
        page_html = render_html(
            dataset,
            title=f"{self._title} · {stage}",
            max_side=self._max_side,
            image_format=self._image_format,
            image_quality=self._image_quality,
        )
        for tracker in trackers:
            tracker.log_html(f"{self._title}/{stage}", str(stage), page_html, step=trainer.current_epoch)

    @override
    def on_exception(
        self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, exception: BaseException
    ) -> None:
        self._clear_hook()

    @override
    def teardown(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, stage: str) -> None:
        self._clear_hook()

    @override
    def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._on_epoch_start(trainer, Stage.TRAIN)

    @override
    def on_validation_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._on_epoch_start(trainer, Stage.VAL)

    @override
    def on_test_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._on_epoch_start(trainer, Stage.TEST)

    @override
    def on_train_batch_start(
        self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self._on_batch_start(trainer, pl_module, Stage.TRAIN, batch_idx)

    @override
    def on_validation_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._on_batch_start(trainer, pl_module, Stage.VAL, batch_idx)

    @override
    def on_test_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._on_batch_start(trainer, pl_module, Stage.TEST, batch_idx)

    @override
    def on_train_batch_end(
        self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        self._on_batch_end(trainer, pl_module, batch, Stage.TRAIN, batch_idx)

    @override
    def on_validation_batch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._on_batch_end(trainer, pl_module, batch, Stage.VAL, batch_idx)

    @override
    def on_test_batch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._on_batch_end(trainer, pl_module, batch, Stage.TEST, batch_idx)


def _stage_num_batches(trainer: lightning.Trainer, stage: Stage) -> int | None:
    attr = {
        Stage.TRAIN: "num_training_batches",
        Stage.VAL: "num_val_batches",
        Stage.TEST: "num_test_batches",
    }.get(stage)
    raw = getattr(trainer, attr, None) if attr is not None else None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        raw = raw[0] if raw else None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    count = int(raw)
    return count if count >= 1 else None


def _parse_stages(stages: Sequence[str]) -> tuple[Stage, ...]:
    if isinstance(stages, (str, bytes, bytearray)) or not isinstance(stages, Sequence) or not stages:
        raise ConfigError(f"samples.stages must be a non-empty sequence of stage names, got {stages!r}.")
    parsed: list[Stage] = []
    for raw in stages:
        try:
            stage = Stage(raw)
        except ValueError as exc:
            valid = [item.value for item in Stage]
            raise ConfigError(f"samples.stages contains unknown stage {raw!r}; expected one of {valid}.") from exc
        if stage in parsed:
            raise ConfigError(f"samples.stages contains duplicate stage {raw!r}.")
        parsed.append(stage)
    return tuple(parsed)


def _extract_images(
    raw: Any,
    *,
    max_count: int,
    normalization: ImageNormalization | None,
) -> list[np.ndarray]:
    if not isinstance(raw, Tensor):
        raise TypeError(f"Expected image tensor, got {type(raw).__name__}.")
    tensor = raw.detach()
    if tensor.ndim == 5:
        tensor = tensor[:, 0]
    if tensor.ndim != 4:
        raise ValueError(f"Expected image tensor [B, C, H, W], got shape {tuple(tensor.shape)}.")
    tensor = tensor[:max_count].cpu()
    if tensor.shape[0] == 0:
        return []

    if normalization is not None:
        channels = tensor.shape[1]
        mean = torch.tensor(normalization.mean[:channels], dtype=torch.float32).view(1, channels, 1, 1)
        std = torch.tensor(normalization.std[:channels], dtype=torch.float32).view(1, channels, 1, 1)
        restored = ((tensor.float() * std + mean) * 255.0).clamp(0.0, 255.0).round().byte()
    elif tensor.dtype == torch.uint8:
        restored = tensor
    else:
        scaled = tensor.float()
        if scaled.numel() > 0 and float(scaled.max()) <= 1.0 + 1e-3:
            scaled = scaled * 255.0
        restored = scaled.clamp(0.0, 255.0).round().byte()

    if restored.shape[1] == 1:
        restored = restored.repeat(1, 3, 1, 1)
    elif restored.shape[1] != 3:
        raise ValueError(f"Expected 1- or 3-channel image tensor, got {restored.shape[1]} channels.")
    array: np.ndarray = np.ascontiguousarray(restored.permute(0, 2, 3, 1).numpy())
    return [array[i] for i in range(array.shape[0])]


def _extract_sources(
    batch: Batch,
    source_resolver: Callable[[int], str | None] | None,
    count: int,
) -> list[str | None]:
    if source_resolver is None:
        return [None] * count
    indices = _batch_meta_sequence(batch.meta, "index")
    if indices is None:
        return [None] * count
    resolved: list[str | None] = []
    for pos in range(count):
        row_index = indices[pos] if pos < len(indices) else None
        if isinstance(row_index, int) and not isinstance(row_index, bool):
            resolved.append(source_resolver(row_index))
        else:
            resolved.append(None)
    return resolved


def _batch_meta_sequence(meta: Mapping[str, Any], key: str | None) -> Sequence[Any] | None:
    if key is None:
        return None
    values = meta.get(key)
    return values if isinstance(values, Sequence) and not isinstance(values, (str, bytes)) else None


def _build_schema_and_targets(
    tasks: Sequence[TaskPreview],
    predictions: Mapping[str, _CapturedTask],
    batch: Batch,
    count: int,
) -> tuple[dict[str, FieldSchema], dict[str, np.ndarray]]:
    schema: dict[str, FieldSchema] = {}
    prepared_targets: dict[str, np.ndarray] = {}
    for task in tasks:
        if task.name not in predictions:
            continue
        if task.has_target and task.name in batch.targets:
            prepared_targets[task.name] = batch.targets[task.name][:count].detach().cpu().numpy()
        if task.kind == "regression":
            if task.has_target:
                schema[f"{task.name}/gt"] = FieldSchema(group=task.name)
            schema[f"{task.name}/pred"] = FieldSchema(group=task.name)
        else:
            if task.has_target:
                schema[f"{task.name}/gt"] = FieldSchema(
                    classes=task.classes,
                    group=task.name,
                    palette_key=task.name,
                )
            schema[f"{task.name}/pred"] = FieldSchema(classes=task.classes, group=task.name, palette_key=task.name)
    return schema, prepared_targets


def _build_dataset(
    *,
    name: str,
    images: Sequence[np.ndarray],
    image_locations: Sequence[str | None],
    batch: Batch,
    predictions: Mapping[str, _CapturedTask],
    tasks: Sequence[TaskPreview],
    source_meta_key: str | None = None,
) -> Dataset:
    count = len(images)
    schema, prepared_targets = _build_schema_and_targets(tasks, predictions, batch, count)

    valid_indices = _batch_meta_sequence(batch.meta, "index")
    source_names = _batch_meta_sequence(batch.meta, source_meta_key)
    samples: list[Sample] = []
    for i in range(count):
        sample_id = f"#{valid_indices[i]}" if valid_indices is not None and i < len(valid_indices) else f"#{i + 1}"
        fields: dict[str, Label] = {}
        metadata: dict[str, Scalar] = {}
        if source_names is not None and i < len(source_names):
            metadata["source"] = str(source_names[i])
        tags: dict[str, None] = {}

        for task in tasks:
            captured = predictions.get(task.name)
            if captured is None:
                continue
            if not bool(captured.finite[i]):
                metadata[f"{task.name}/non_finite"] = True
                tags["non-finite"] = None
                continue
            targets = prepared_targets.get(task.name)
            populator = _POPULATORS[task.kind]
            correct = populator(task, i, preds=captured.values, targets=targets, fields=fields, metadata=metadata)
            if correct is False:
                tags["mistake"] = None

        samples.append(
            Sample(
                id=sample_id,
                image=Image(pixels=images[i], source=image_locations[i]),
                fields=fields,
                metadata=metadata,
                tags=tuple(tags),
            )
        )
    return Dataset(name=name, samples=samples, schema=schema)


class _TaskPopulator(Protocol):
    def __call__(
        self,
        task: TaskPreview,
        index: int,
        *,
        preds: np.ndarray,
        targets: np.ndarray | None,
        fields: dict[str, Label],
        metadata: dict[str, Scalar],
    ) -> bool | None: ...


def _populate_classification(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    probs = preds[index]
    pred_idx = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx])
    fields[f"{task.name}/pred"] = Classification(task.classes[pred_idx], confidence=pred_conf)
    if targets is None:
        return None

    target_row = targets[index]
    if target_row.ndim == 1 and target_row.size > 1:
        if float(target_row.sum()) <= 0.0:
            return None
        gt_idx = int(np.argmax(target_row))
        fields[f"{task.name}/gt"] = Classification(task.classes[gt_idx], confidence=float(target_row[gt_idx]))
        return None
    gt_idx = int(np.asarray(target_row).reshape(-1)[0])
    if task.ignore_index is not None and gt_idx == task.ignore_index:
        return None
    fields[f"{task.name}/gt"] = Classification(task.classes[gt_idx])
    correct = pred_idx == gt_idx
    metadata[f"{task.name}/correct"] = correct
    return correct


def _populate_binary_classification(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    prob = float(np.asarray(preds[index]).reshape(-1)[0])
    pred_idx = int(prob > task.threshold)
    pred_conf = prob if pred_idx == 1 else 1.0 - prob
    fields[f"{task.name}/pred"] = Classification(task.classes[pred_idx], confidence=pred_conf)
    if targets is None:
        return None

    target_row = targets[index]
    if target_row.ndim == 1 and target_row.size == 2:
        if float(target_row.sum()) <= 0.0:
            return None
        p_pos = float(target_row[1])
        gt_idx = int(p_pos >= 0.5)
        gt_conf = p_pos if gt_idx == 1 else float(target_row[0])
        fields[f"{task.name}/gt"] = Classification(task.classes[gt_idx], confidence=gt_conf)
        return None
    raw_gt = np.asarray(target_row).reshape(-1)[0]
    if np.issubdtype(targets.dtype, np.floating):
        gt_idx = int(float(raw_gt) >= 0.5)
    else:
        gt_idx = int(raw_gt)
        if task.ignore_index is not None and gt_idx == task.ignore_index:
            return None
    fields[f"{task.name}/gt"] = Classification(task.classes[gt_idx])
    correct = pred_idx == gt_idx
    metadata[f"{task.name}/correct"] = correct
    return correct


def _populate_multilabel(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    probs = preds[index]
    pred_indices = [idx for idx in range(len(task.classes)) if float(probs[idx]) > task.threshold]
    fields[f"{task.name}/pred"] = Classifications(
        tuple(Classification(task.classes[idx], confidence=float(probs[idx])) for idx in pred_indices)
    )
    if targets is None:
        return None

    target_row = targets[index]
    gt_indices = [idx for idx in range(len(task.classes)) if float(target_row[idx]) >= 0.5]
    fields[f"{task.name}/gt"] = Classifications(tuple(Classification(task.classes[idx]) for idx in gt_indices))
    correct = pred_indices == gt_indices
    metadata[f"{task.name}/correct"] = correct
    return correct


def _populate_segmentation(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    pred_mask = np.asarray(preds[index], dtype=np.int64)
    fields[f"{task.name}/pred"] = Segmentation.from_index_mask(pred_mask, task.classes)
    if targets is None:
        return None

    gt_mask = targets[index].astype(np.int64)
    fields[f"{task.name}/gt"] = Segmentation.from_index_mask(gt_mask, task.classes, ignore_index=task.ignore_index)

    valid = gt_mask != task.ignore_index if task.ignore_index is not None else np.ones(gt_mask.shape, dtype=np.bool_)
    ious: list[float] = []
    for class_idx in range(len(task.classes)):
        gt_cls = (gt_mask == class_idx) & valid
        pred_cls = (pred_mask == class_idx) & valid
        union = int((gt_cls | pred_cls).sum())
        if union > 0:
            ious.append(int((gt_cls & pred_cls).sum()) / union)
    metadata[f"{task.name}/iou"] = float(np.mean(ious)) if ious else float("nan")
    return None


def _populate_binary_segmentation(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    fg_name = task.classes[1] if len(task.classes) > 1 else "foreground"
    pred_prob = np.asarray(preds[index]).squeeze(0) if preds[index].ndim == 3 else preds[index]
    pred_pos = np.asarray(pred_prob > task.threshold, dtype=np.bool_)
    fields[f"{task.name}/pred"] = Segmentation({fg_name: pred_pos}) if pred_pos.any() else Segmentation()
    if targets is None:
        return None

    gt_raw = targets[index].astype(np.int64)
    valid = gt_raw != task.ignore_index if task.ignore_index is not None else np.ones(gt_raw.shape, dtype=np.bool_)
    gt_pos = np.asarray((gt_raw == 1) & valid, dtype=np.bool_)
    fields[f"{task.name}/gt"] = Segmentation({fg_name: gt_pos}) if gt_pos.any() else Segmentation()
    pred_valid = pred_pos & valid
    union = int((gt_pos | pred_valid).sum())
    metadata[f"{task.name}/iou"] = int((gt_pos & pred_valid).sum()) / union if union > 0 else float("nan")
    return None


def _populate_regression(
    task: TaskPreview,
    index: int,
    *,
    preds: np.ndarray,
    targets: np.ndarray | None,
    fields: dict[str, Label],
    metadata: dict[str, Scalar],
) -> bool | None:
    pred_vec = np.asarray(preds[index], dtype=np.float64).reshape(-1)
    fields[f"{task.name}/pred"] = _to_regression_label(pred_vec)
    if targets is None:
        return None

    gt_vec = np.asarray(targets[index], dtype=np.float64).reshape(-1)
    fields[f"{task.name}/gt"] = _to_regression_label(gt_vec)
    metadata[f"{task.name}/mae"] = float(np.abs(pred_vec - gt_vec).mean())
    return None


def _to_regression_label(vec: np.ndarray) -> Regression:
    if vec.size == 1:
        return Regression(float(vec[0]))
    return Regression({f"y{idx}": float(val) for idx, val in enumerate(vec)})


_POPULATORS: dict[PreviewKind, _TaskPopulator] = {
    "classification": _populate_classification,
    "binary_classification": _populate_binary_classification,
    "multilabel": _populate_multilabel,
    "segmentation": _populate_segmentation,
    "binary_segmentation": _populate_binary_segmentation,
    "regression": _populate_regression,
}

SUPPORTED_PREVIEW_KINDS: frozenset[str] = frozenset(_POPULATORS)
