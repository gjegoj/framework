"""Structural Protocol ports decoupling framework layers and external libraries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from src.core.entities import BackboneOutput, Batch, PreprocessInfo

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    """Output of a training objective step."""

    loss: Tensor
    metrics: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class SplitStrategy(Protocol):
    """Splits row indices into named subsets such as train, val, and test."""

    def split(self, frame: Any) -> dict[str, list[int]]: ...


@runtime_checkable
class SampleTransform(Protocol):
    """Transforms a single sample and exposes preprocessing metadata when present."""

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]: ...

    def preprocess_info(self) -> PreprocessInfo | None: ...


@runtime_checkable
class BatchTransform(Protocol):
    """Transforms a collated batch (e.g., MixUp or CutMix)."""

    def __call__(self, batch: Batch) -> Batch: ...


@runtime_checkable
class Model(Protocol):
    """Contract for trainable composite models."""

    def forward(self, inputs: dict[str, Any]) -> dict[str, Tensor]: ...

    def extract_features(self, inputs: dict[str, Any]) -> BackboneOutput: ...


@runtime_checkable
class Objective(Protocol):
    """Composable training objective evaluated on model outputs and a batch."""

    name: str

    def compute(
        self,
        model_outputs: dict[str, Tensor],
        batch: Batch,
        stage: str,
        features: BackboneOutput | None = None,
    ) -> ObjectiveResult: ...


@runtime_checkable
class ExperimentTracker(Protocol):
    """Experiment logging destination (local CSV, ClearML, etc.)."""

    def log_params(self, params: Mapping[str, Any]) -> None: ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, path: Path, name: str | None = None) -> None: ...

    def log_image(self, name: str, image_bytes: bytes, step: int | None = None) -> None: ...

    def finish(self) -> None: ...


@runtime_checkable
class SampleVisualizer(Protocol):
    """Port for rendering visual inspection artifacts without framework coupling."""

    def render(self, samples: Sequence[Any], predictions: Sequence[Any] | None = None) -> list[Any]: ...
