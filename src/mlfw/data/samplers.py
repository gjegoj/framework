"""DataLoader sampler abstraction and inverse-frequency class balancing."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter

import pandas as pd
from torch.utils.data import Sampler, WeightedRandomSampler

from mlfw.core import CATALOG, Category, ConfigError, DataError, Registry
from mlfw.data.columns import require_column_values, validate_column


class TrainSampler(ABC):
    """Builds a PyTorch `Sampler` for the training split from its table."""

    @abstractmethod
    def build(self, train_frame: pd.DataFrame) -> Sampler[int]:
        """Construct a sampler aligned with positional rows of `train_frame`.

        Args:
            train_frame (pd.DataFrame): Prepared training split table.

        Returns:
            Sampler[int]: PyTorch sampler yielding positional row indices.
        """


sampler_registry: Registry[TrainSampler] = CATALOG.registry(Category.SAMPLERS)


@sampler_registry.register("weighted")
class WeightedClassSampler(TrainSampler):
    """Weight training draws by ``1 / count(value) ** power`` using raw column values.

    Use one spelling per class when balancing labels. Individual batches can be imbalanced.
    Drawing every row without replacement changes only the order.

    Args:
        column (str): Table column whose value frequencies determine sample weights.
        power (float): Balancing exponent in ``(0.0, 1.0]`` (``1.0`` for full balancing, ``0.5`` for
            square-root sampling under severe imbalance). Defaults to ``1.0``.
        num_samples (int | None): Number of samples drawn per epoch; defaults to ``len(train_frame)``.
        replacement (bool): Whether rows are drawn with replacement. Defaults to ``True``.
    """

    def __init__(
        self,
        column: str,
        *,
        power: float = 1.0,
        num_samples: int | None = None,
        replacement: bool = True,
    ) -> None:
        self.column = validate_column(column, context="WeightedClassSampler")
        if (
            isinstance(power, bool)
            or not isinstance(power, (int, float))
            or not math.isfinite(power)
            or not (0.0 < power <= 1.0)
        ):
            raise ConfigError(f"WeightedClassSampler: 'power' must be in (0.0, 1.0], got {power!r}.")
        if num_samples is not None and (
            isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1
        ):
            raise ConfigError(f"WeightedClassSampler: 'num_samples' must be an int >= 1, got {num_samples!r}.")
        self.power = float(power)
        self.num_samples = num_samples
        self.replacement = replacement

    def build(self, train_frame: pd.DataFrame) -> WeightedRandomSampler:
        """Compute inverse-frequency weights from ``train_frame[self.column]``.

        Args:
            train_frame (pd.DataFrame): Prepared training split table.

        Returns:
            WeightedRandomSampler: Sampler aligned with positional rows of `train_frame`.

        Raises:
            ConfigError: If `self.column` is missing or `num_samples` exceeds rows without replacement.
            DataError: If `train_frame` is empty or `self.column` contains missing values.
        """
        if len(train_frame) == 0:
            raise DataError("WeightedClassSampler: cannot build sampler for an empty training split.")
        values = require_column_values(train_frame, self.column, context="WeightedClassSampler").tolist()
        counts = Counter(values)
        weights = [1.0 / (counts[val] ** self.power) for val in values]
        sample_count = self.num_samples if self.num_samples is not None else len(weights)
        if not self.replacement and sample_count > len(weights):
            raise ConfigError(
                f"WeightedClassSampler: cannot draw {sample_count} samples from {len(weights)} rows "
                "without replacement.",
            )
        return WeightedRandomSampler(weights=weights, num_samples=sample_count, replacement=self.replacement)
