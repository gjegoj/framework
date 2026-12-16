"""Framework ABC extension points and structural Protocol ports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from mlfw.core.entities import Batch, DatasetInfo, InputInfo, Sample, TargetInfo
from mlfw.core.taxonomy import Geometry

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
    """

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
    """Experiment logging destination (local CSV, ClearML, etc.)."""

    @abstractmethod
    def log_params(self, params: Mapping[str, Any]) -> None:
        """Record experiment configuration parameters."""

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Record scalar metrics at the given training step."""

    @abstractmethod
    def log_artifact(self, path: Path, name: str | None = None) -> None:
        """Upload or store a file artifact."""

    @abstractmethod
    def log_image(self, name: str, image_bytes: bytes, step: int | None = None) -> None:
        """Log a rendered image buffer."""

    @abstractmethod
    def finish(self) -> None:
        """Flush pending logs and close the tracking session."""
