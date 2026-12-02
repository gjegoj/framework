"""DataLoader sampler abstraction and inverse-frequency class balancing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping

import pandas as pd
from torch.utils.data import Sampler, WeightedRandomSampler

from mlfw.core import CATALOG, Category, ConfigError, Registry
from mlfw.data.encoders import ClassIndexedTarget, TargetEncoder


class TrainSampler(ABC):
    """Builds a PyTorch `Sampler` for the training split using fitted target encoders."""

    @abstractmethod
    def build(
        self,
        train_frame: pd.DataFrame,
        targets: Mapping[str, TargetEncoder],
    ) -> Sampler[int]:
        """Construct a sampler aligned with positional rows of `train_frame`."""


sampler_registry: Registry[TrainSampler] = CATALOG.registry(Category.SAMPLERS)


@sampler_registry.register("weighted")
class WeightedClassSampler(TrainSampler):
    """Builds a PyTorch `WeightedRandomSampler` using inverse class frequencies on train."""

    def __init__(self, target: str, num_samples: int | None = None, replacement: bool = True) -> None:
        if num_samples is not None and num_samples < 1:
            raise ConfigError(f"WeightedClassSampler: 'num_samples' must be >= 1, got {num_samples}.")
        self.target = target
        self.num_samples = num_samples
        self.replacement = replacement

    def build(
        self,
        train_frame: pd.DataFrame,
        targets: Mapping[str, TargetEncoder],
    ) -> WeightedRandomSampler:
        """Compute inverse-frequency sample weights from `train_frame` for `self.target`."""
        encoder = targets.get(self.target)
        if encoder is None:
            raise ConfigError(
                f"WeightedClassSampler: target '{self.target}' not found in {sorted(targets)}.",
            )
        if not isinstance(encoder, ClassIndexedTarget):
            raise ConfigError(
                "WeightedClassSampler requires a ClassIndexedTarget, "
                f"got {type(encoder).__name__} for '{self.target}'.",
            )

        labels = encoder.class_indices(train_frame)
        counts = Counter(labels)
        weights = [1.0 / counts[label] for label in labels]
        sample_count = self.num_samples if self.num_samples is not None else len(weights)
        if not self.replacement and sample_count > len(weights):
            raise ConfigError(
                f"WeightedClassSampler: cannot draw {sample_count} samples from {len(weights)} rows "
                "without replacement.",
            )
        return WeightedRandomSampler(weights=weights, num_samples=sample_count, replacement=self.replacement)
