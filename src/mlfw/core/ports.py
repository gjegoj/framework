"""Framework ABC extension points and structural Protocol ports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from mlfw.core.entities import Batch, Curve, DatasetInfo, InputInfo, Matrix, Sample, TargetInfo
from mlfw.core.taxonomy import ArtifactKind, Geometry

if TYPE_CHECKING:
    from torch import Tensor


class DataSource(ABC):
    """Provide one table to a splitter or pre-split tables with no splitter.

    For table datasets, return a pandas DataFrame or a mapping of stage names
    (``train``, ``val``, ``test``) to DataFrames. Filter unwanted rows here.
    """

    @abstractmethod
    def load(self) -> Any:
        """Load the raw dataset table or mapping of split name to table."""


class InputEncoder(ABC):
    """Decode one model input or auxiliary stream.

    For model inputs, ``describe(name)`` declares the modality. Set ``geometry`` to
    ``Geometry.IMAGE`` for images that participate in spatial transforms.
    Auxiliary streams use only ``validate`` and ``load``. Transforms see the raw
    values in ``sample.aux``, which the dataset discards before collation.
    """

    @property
    def geometry(self) -> Geometry:
        """How raw values participate in spatial transforms before encoding."""
        return Geometry.NONE

    @abstractmethod
    def describe(self, name: str) -> InputInfo:
        """Return modality metadata for this input stream."""

    def validate(self, frame: Any) -> None:
        """Check each retained split before target fitting, without decoding samples."""
        del frame

    @abstractmethod
    def load(self, row: Mapping[str, Any]) -> Any:
        """Load the raw sample value from `row` before sample transforms run."""

    def encode(self, value: Any) -> Any:
        """Finalize the post-transform input value ready for batch collation."""
        return value


class TargetEncoder(ABC):
    """Fit on train, load a raw target per row, then encode the transformed value.

    The experiment builder passes the task key as ``name`` to the constructor.
    Return that name in ``TargetInfo``. For masks, set ``geometry=Geometry.MASK``
    there so image transforms and the task share the same spatial contract.
    With multiple images, expose ``image_input`` to identify the matching image.
    For schema-only carry-over heads without a dataset column, return ``has_column=False``
    and implement ``describe()`` returning ``TargetInfo(..., has_target=False)``;
    ``fit``, ``validate``, ``load``, and ``encode`` must not be called when ``has_column`` is ``False``.
    """

    @property
    def has_column(self) -> bool:
        """Whether this encoder reads target values from dataset columns."""
        return True

    def describe(self) -> TargetInfo:
        """Describe a carry-over or teacher head without fitting the encoder or reading dataset rows."""
        raise NotImplementedError(f"{type(self).__name__} does not support schema-only describe() without a column.")

    @abstractmethod
    def fit(self, train_frame: Any) -> TargetInfo:
        """Infer metadata and encoding tables strictly from `train_frame`."""

    @abstractmethod
    def load(self, row: Mapping[str, Any]) -> Any:
        """Extract or decode the raw target value from `row` before sample transforms run."""

    @abstractmethod
    def encode(self, value: Any) -> Tensor:
        """Finalize the post-transform target value into a training tensor."""

    def validate(self, frame: Any) -> None:
        """Validate (or register eval state for) a non-train split after `fit()`."""
        del frame


@runtime_checkable
class ImageAligned(Protocol):
    """Encoder spatially aligned to a specific named image input stream."""

    @property
    def image_input(self) -> str | None: ...


@runtime_checkable
class CheckpointWeights(Protocol):
    """Callback supplying alternative weights when saving weights-only checkpoints."""

    def checkpoint_state_dict(self) -> dict[str, Tensor] | None: ...


class SplitStrategy(ABC):
    """Assign each row once to train, val or test before capping or sampling."""

    @abstractmethod
    def split(self, frame: Any) -> dict[str, list[int]]:
        """Return ordered zero-based row positions per stage, with a nonempty train split.

        Treat the frame as read-only. Its zero-based index records original row positions.
        Preserve those positions when sorting. Keep IDs used for splitting in columns.
        """


type SampleTransform = Callable[[Sample], Sample]
type BatchTransform = Callable[[Batch], Batch]


class ImageTransformPipeline(ABC):
    """Transform selected images and their aligned masks in a decoded sample.

    The resolved pipeline lists the image keys it handles in ``inputs``. Set ``views``
    above one only when stacking multiple draws of a single image.
    """

    inputs: tuple[str, ...] | None = None
    views: int = 1

    @abstractmethod
    def resolve_targets(
        self,
        image_inputs: Sequence[str],
        masks_by_image: Mapping[str, Sequence[str]] | None = None,
        aux_masks_by_image: Mapping[str, Sequence[str]] | None = None,
    ) -> ImageTransformPipeline:
        """Return a pipeline configured with concrete image inputs and aligned mask/aux targets."""

    @abstractmethod
    def __call__(self, sample: Sample) -> Sample:
        """Apply image and mask transforms to a single decoded `Sample`."""


class BatchTransformPipeline(ABC):
    """Batch transform pipeline that resolves its inputs and target contracts against `DatasetInfo`."""

    @abstractmethod
    def resolve_targets(self, dataset_info: DatasetInfo) -> BatchTransform:
        """Return a transform bound to concrete image inputs and compatible dataset targets."""

    @abstractmethod
    def __call__(self, batch: Batch) -> Batch:
        """Apply the batch transform to a collated `Batch`."""


class ExperimentTracker(ABC):
    """One destination for a run spanning fit and optional test.

    Curves and matrices contain detached CPU tensors shared read-only across destinations.
    """

    @abstractmethod
    def start(self, config: Mapping[str, Any]) -> None:
        """Open the run and record the resolved experiment configuration."""

    @abstractmethod
    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        """Record the original key, optionally paired with a ``(chart_title, series_name)`` route.

        Used to group expanded per-class scalars under a class name or per-source test scalars
        under ``test/<source>`` on the overall metric chart.
        """

    @abstractmethod
    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        """Draw one named line. Lines with the same title and step share a plot."""

    @abstractmethod
    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        """Draw one matrix with its first row at the top."""

    @abstractmethod
    def finish(self, *, failed: bool) -> None:
        """Flush and close the run, including after a partial start. Safe to repeat."""


@runtime_checkable
class ArtifactTracker(Protocol):
    """Tracker destination capable of storing run files (configs, exports, checkpoints)."""

    def log_artifact(
        self,
        path: Path,
        *,
        sidecars: Sequence[Path] = (),
        kind: ArtifactKind | str = ArtifactKind.ARTIFACT,
    ) -> None: ...


@runtime_checkable
class HtmlTracker(Protocol):
    """Tracker destination capable of rendering self-contained HTML pages inline."""

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None: ...


@runtime_checkable
class SummaryTracker(Protocol):
    """Tracker destination capable of storing run-level scalar summary metrics (single values)."""

    def log_summary(self, metrics: Mapping[str, float]) -> None: ...
