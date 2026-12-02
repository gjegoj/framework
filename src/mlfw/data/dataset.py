"""PyTorch Dataset and batch collation producing typed `Sample` and `Batch` objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from mlfw.core import Batch, DataError, InputEncoder, Sample, SampleTransform, TargetEncoder
from mlfw.data.encoders import to_contiguous_tensor


def _collate_mapping(mappings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = list(mappings[0].keys())
    collated: dict[str, Any] = {}
    for key in keys:
        values = [mapping[key] for mapping in mappings]
        if all(isinstance(v, (torch.Tensor, np.ndarray)) for v in values):
            collated[key] = torch.stack([to_contiguous_tensor(v) for v in values], dim=0)
        else:
            collated[key] = values
    return collated


def _collate_targets(mappings: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
    if not mappings[0]:
        return {}
    collated: dict[str, torch.Tensor] = {}
    for key in mappings[0]:
        values = [mapping[key] for mapping in mappings]
        if not all(isinstance(v, (torch.Tensor, np.ndarray)) for v in values):
            raise DataError(f"Target '{key}' must encode to Tensor/ndarray for collation.")
        collated[key] = torch.stack([to_contiguous_tensor(v) for v in values], dim=0)
    return collated


def collate_batch(samples: Sequence[Sample]) -> Batch:
    """Collate `Sample` items returned by `TableDataset` into a typed `Batch`."""
    if not samples:
        raise DataError("Cannot collate an empty sample list.")

    inputs = _collate_mapping([sample.inputs for sample in samples])
    targets = _collate_targets([sample.targets for sample in samples])
    meta = {key: [sample.meta[key] for sample in samples] for key in samples[0].meta}
    return Batch(inputs=inputs, targets=targets, meta=meta, batch_size=len(samples))


class TableDataset(Dataset[Sample]):
    """Map-style dataset running `load -> transform -> encode` per `Sample`."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        inputs: Mapping[str, InputEncoder],
        targets: Mapping[str, TargetEncoder],
        transforms: Sequence[SampleTransform] = (),
        meta_columns: Sequence[str] = (),
    ) -> None:
        self._records: list[dict[str, Any]] = frame.to_dict(orient="records")
        self._inputs = dict(inputs)
        self._targets = dict(targets)
        self._transforms = tuple(transforms)
        self._meta_columns = tuple(meta_columns)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Sample:
        row = self._records[index]
        sample = Sample(
            inputs={name: encoder.load(row) for name, encoder in self._inputs.items()},
            targets={name: encoder.load(row) for name, encoder in self._targets.items()},
            meta={"index": index, **{col: row[col] for col in self._meta_columns if col in row}},
        )
        for transform in self._transforms:
            sample = transform(sample)
        return Sample(
            inputs={name: self._inputs[name].encode(val) for name, val in sample.inputs.items()},
            targets={name: self._targets[name].encode(val) for name, val in sample.targets.items()},
            meta=sample.meta,
        )
