"""Framework ABC extension points and structural Protocol ports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from mlfw.core.entities import BackboneOutput, Batch, DatasetInfo, InputInfo, ModelOutput, Sample, TargetInfo
from mlfw.core.taxonomy import Geometry

if TYPE_CHECKING:
    from torch import Tensor


class DataSource(ABC):
    """Dataset source returning a table or pre-split tables keyed by subset name."""

    @abstractmethod
    def load(self) -> Any:
        """Load the raw dataset table or mapping of split name to table."""


class InputEncoder(ABC):
    """Decodes and validates one named input stream across load -> transform -> encode."""

    @property
    def geometry(self) -> Geometry:
        """How raw values participate in spatial transforms before encoding."""
        return Geometry.NONE

    @abstractmethod
    def describe(self, name: str) -> InputInfo:
        """Return modality metadata for this input stream."""

    @abstractmethod
    def load(self, row: Mapping[str, Any]) -> Any:
        """Load the raw sample value from `row` before sample transforms run."""

    def encode(self, value: Any) -> Any:
        """Finalize the post-transform input value ready for batch collation."""
        return value


class TargetEncoder(ABC):
    """Encodes one task target across fit (train-only) -> load (pre-transform) -> encode (tensor)."""

    @property
    def geometry(self) -> Geometry:
        """How raw values participate in spatial transforms before encoding."""
        return Geometry.NONE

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
class SpatialMaskTarget(Protocol):
    """Target encoder that can explicitly bind to one named image input stream."""

    @property
    def image_input(self) -> str | None: ...


class SplitStrategy(ABC):
    """Splits row indices into named subsets such as train, val, and test."""

    @abstractmethod
    def split(self, frame: Any) -> dict[str, list[int]]:
        """Partition `frame` rows into subset name -> index list."""


@runtime_checkable
class SampleTransform(Protocol):
    """Transforms a single decoded `Sample`."""

    def __call__(self, sample: Sample) -> Sample: ...


class ImageTransformPipeline(ABC):
    """Image transform pipeline that resolves its inputs and masks against dataset geometry."""

    @abstractmethod
    def resolve_targets(
        self,
        image_inputs: Sequence[str],
        masks_by_image: Mapping[str, Sequence[str]] | None = None,
        aux_masks_by_image: Mapping[str, Sequence[str]] | None = None,
    ) -> SampleTransform:
        """Return a pipeline configured with concrete image inputs and aligned mask/aux targets."""

    @abstractmethod
    def __call__(self, sample: Sample) -> Sample:
        """Apply image and mask transforms to a single decoded `Sample`."""


@runtime_checkable
class BatchTransform(Protocol):
    """Transforms a collated `Batch`."""

    def __call__(self, batch: Batch) -> Batch: ...


class BatchTransformPipeline(ABC):
    """Batch transform pipeline that resolves its inputs and target contracts against `DatasetInfo`."""

    @abstractmethod
    def resolve_targets(self, dataset_info: DatasetInfo) -> BatchTransform:
        """Return a transform bound to concrete image inputs and compatible dataset targets."""

    @abstractmethod
    def __call__(self, batch: Batch) -> Batch:
        """Apply the batch transform to a collated `Batch`."""


@runtime_checkable
class Model(Protocol):
    """Contract for trainable composite models."""

    def forward(self, inputs: dict[str, Any]) -> ModelOutput: ...

    def extract_features(self, inputs: dict[str, Any]) -> BackboneOutput: ...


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
