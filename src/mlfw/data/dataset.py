"""PyTorch Dataset and batch collation producing typed `Batch` objects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from mlfw.core import Batch, DataError, InputEncoder, SampleTransform
from mlfw.data.encoders import TargetEncoder, to_contiguous_tensor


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


def collate_batch(samples: Sequence[Mapping[str, Any]]) -> Batch:
    """Collate sample dictionaries returned by `TableDataset` into a typed `Batch`."""
    if not samples:
        raise DataError("Cannot collate an empty sample list.")

    inputs = _collate_mapping([sample["inputs"] for sample in samples])
    targets = _collate_mapping([sample["targets"] for sample in samples]) if samples[0]["targets"] else {}
    meta = {key: [sample["meta"][key] for sample in samples] for key in samples[0]["meta"]}
    return Batch(inputs=inputs, targets=targets, meta=meta)


class TableDataset(Dataset[dict[str, Any]]):
    """Map-style dataset running `load -> transform -> encode` per sample."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        inputs: Mapping[str, InputEncoder],
        targets: Mapping[str, TargetEncoder],
        transforms: Mapping[str, SampleTransform] | None = None,
        image_mask_targets: Mapping[str, Sequence[str]] | None = None,
        meta_columns: Sequence[str] = (),
    ) -> None:
        self._records: list[dict[str, Any]] = frame.to_dict(orient="records")
        self._inputs = dict(inputs)
        self._targets = dict(targets)
        self._transforms = dict(transforms or {})
        self._image_mask_targets = {key: tuple(masks) for key, masks in (image_mask_targets or {}).items()}
        self._meta_columns = tuple(meta_columns)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._records[index]
        raw_inputs: dict[str, Any] = {name: encoder.load(row) for name, encoder in self._inputs.items()}
        raw_targets: dict[str, Any] = {name: encoder.load(row) for name, encoder in self._targets.items()}

        self._apply_transforms(raw_inputs, raw_targets)

        encoded_inputs = {name: self._inputs[name].encode(val) for name, val in raw_inputs.items()}
        encoded_targets = {name: self._targets[name].encode(val) for name, val in raw_targets.items()}

        meta: dict[str, Any] = {"index": index}
        for col in self._meta_columns:
            if col in row:
                meta[col] = row[col]

        return {"inputs": encoded_inputs, "targets": encoded_targets, "meta": meta}

    def _apply_transforms(self, raw_inputs: dict[str, Any], raw_targets: dict[str, Any]) -> None:
        for input_name, transform in self._transforms.items():
            if input_name not in raw_inputs:
                continue
            mask_names = self._image_mask_targets.get(input_name, ())
            payload: dict[str, Any] = {"image": raw_inputs[input_name]}
            if mask_names:
                payload["masks"] = [raw_targets[name] for name in mask_names]

            transformed = transform(payload)
            raw_inputs[input_name] = transformed["image"]
            if mask_names:
                for mask_name, moved_mask in zip(mask_names, transformed["masks"], strict=True):
                    raw_targets[mask_name] = moved_mask
