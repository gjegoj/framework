"""PyTorch Dataset and batch collation producing typed `Sample` and `Batch` objects."""

from __future__ import annotations

import copy
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, default_collate

from mlfw.core import Batch, ConfigError, DataError, InputEncoder, Sample, SampleTransform, TargetEncoder
from mlfw.data.encoders import to_contiguous_tensor
from mlfw.data.encoders.base import FileReader
from mlfw.data.encoders.image import ImageEncoder
from mlfw.data.encoders.mask import MaskEncoder, MaskInputEncoder
from mlfw.data.sources import SOURCE_COLUMN

type BuiltinFileEncoder = ImageEncoder | MaskInputEncoder | MaskEncoder
_BUILTIN_FILE_ENCODER_TYPES = (ImageEncoder, MaskInputEncoder, MaskEncoder)


def _is_builtin_file_encoder(encoder: object) -> TypeGuard[BuiltinFileEncoder]:
    return type(encoder) in _BUILTIN_FILE_ENCODER_TYPES


def _with_reader[T](mapping: dict[str, T], reader: FileReader) -> dict[str, T]:
    updated = mapping.copy()
    for name, encoder in mapping.items():
        if _is_builtin_file_encoder(encoder) and encoder.column is not None:
            clone = copy.copy(encoder)
            clone._file_reader = reader
            updated[name] = clone
    return updated


def _require_matching_keys(mappings: Sequence[Mapping[str, Any]], *, section: str) -> tuple[str, ...]:
    expected = tuple(mappings[0].keys())
    expected_set = set(expected)
    for idx, mapping in enumerate(mappings[1:], start=1):
        if set(mapping.keys()) != expected_set:
            diff = sorted(set(mapping.keys()) ^ expected_set)
            raise DataError(f"Sample {idx} disagrees with sample 0 on {section} keys {diff}.")
    return expected


def _collate_values(values: Sequence[Any], *, key: str, require_tensor: bool = False) -> Any:
    if all(isinstance(v, (torch.Tensor, np.ndarray)) for v in values):
        try:
            return default_collate([to_contiguous_tensor(v) for v in values])
        except RuntimeError as exc:
            raise DataError(f"Cannot stack '{key}' across batch: {exc}") from exc
    if not require_tensor and all(isinstance(v, Mapping) for v in values):
        nested_keys = _require_matching_keys(values, section=f"inputs.{key}")
        return {k: _collate_values([v[k] for v in values], key=f"{key}.{k}") for k in nested_keys}
    if require_tensor:
        raise DataError(f"Target '{key}' must encode to Tensor/ndarray for collation.")
    return list(values)


def collate_batch(samples: Sequence[Sample]) -> Batch:
    """Collate `Sample` items returned by `TableDataset` into a typed `Batch`."""
    if not samples:
        raise DataError("Cannot collate an empty sample list.")

    input_keys = _require_matching_keys([s.inputs for s in samples], section="inputs")
    target_keys = _require_matching_keys([s.targets for s in samples], section="targets")
    meta_keys = _require_matching_keys([s.meta for s in samples], section="meta")

    inputs = {k: _collate_values([s.inputs[k] for s in samples], key=k) for k in input_keys}
    targets: dict[str, torch.Tensor] = {
        k: _collate_values([s.targets[k] for s in samples], key=k, require_tensor=True) for k in target_keys
    }
    meta = {k: [s.meta[k] for s in samples] for k in meta_keys}
    return Batch(inputs=inputs, size=len(samples), targets=targets, meta=meta)


class TableDataset(Dataset[Sample]):
    """Map-style dataset running `load -> transform -> encode` per `Sample`."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        inputs: Mapping[str, InputEncoder],
        targets: Mapping[str, TargetEncoder],
        aux: Mapping[str, InputEncoder] | None = None,
        transforms: Sequence[SampleTransform] = (),
        meta_columns: Sequence[str] = (),
    ) -> None:
        missing_meta = [col for col in meta_columns if col not in frame.columns]
        if missing_meta:
            raise ConfigError(
                f"TableDataset: meta_columns {missing_meta} not found in table columns {list(frame.columns)}.",
            )
        self._length = len(frame)
        self._columns: dict[str, tuple[Any, ...]] = {str(col): tuple(frame[col].tolist()) for col in frame.columns}
        raw_sources = self._columns.get(SOURCE_COLUMN)
        self.source_names: tuple[str, ...] = (
            tuple(dict.fromkeys(str(item) for item in raw_sources)) if raw_sources is not None else ()
        )
        self._inputs = dict(inputs)
        self._targets = dict(targets)
        self._aux = dict(aux or {})
        self.transforms = tuple(transforms)
        resolved_meta = list(dict.fromkeys(meta_columns))
        if SOURCE_COLUMN in self._columns and SOURCE_COLUMN not in resolved_meta:
            resolved_meta.append(SOURCE_COLUMN)
        self._meta_columns = tuple(resolved_meta)

    @property
    def columns(self) -> Mapping[str, tuple[Any, ...]]:
        """Read-only view of immutable raw table columns retained for loading and summary statistics."""
        return MappingProxyType(self._columns)

    @property
    def targets(self) -> Mapping[str, TargetEncoder]:
        """Read-only view of active target encoders attached to this dataset."""
        return MappingProxyType(self._targets)

    def file_fields(self) -> tuple[tuple[str, BuiltinFileEncoder], ...]:
        """Return built-in image and mask encoders with table columns in stable inputs -> targets -> aux order."""
        fields: list[tuple[str, BuiltinFileEncoder]] = []
        for mapping in (self._inputs, self._targets, self._aux):
            for encoder in mapping.values():
                if _is_builtin_file_encoder(encoder) and encoder.column is not None:
                    fields.append((encoder.column, encoder))
        return tuple(fields)

    @contextmanager
    def use_file_reader(self, reader: FileReader) -> Generator[None, None, None]:
        """Temporarily attach ``reader`` to shallow copies of built-in file encoders on this dataset."""
        original = self._inputs, self._targets, self._aux
        try:
            self._inputs = _with_reader(self._inputs, reader)
            self._targets = _with_reader(self._targets, reader)
            self._aux = _with_reader(self._aux, reader)
            yield
        finally:
            self._inputs, self._targets, self._aux = original

    def resolve_source(self, input_name: str, row_index: int) -> str | None:
        """Return the source path or URL for ``input_name`` at ``row_index`` without decoding pixels."""
        encoder = self._inputs.get(input_name)
        if not isinstance(encoder, ImageEncoder) or row_index < 0 or row_index >= self._length:
            return None
        values = self._columns.get(encoder.column)
        if values is None:
            return None
        item = values[row_index]
        if not isinstance(item, str) or not item.strip():
            return None
        cleaned = item.strip()
        if cleaned.startswith(("http://", "https://")) or Path(cleaned).is_absolute() or encoder.root_dir is None:
            return cleaned
        return str(encoder.root_dir / cleaned)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> Sample:
        row = {col: values[index] for col, values in self._columns.items()}
        sample = Sample(
            inputs={name: encoder.load(row) for name, encoder in self._inputs.items()},
            targets={name: encoder.load(row) for name, encoder in self._targets.items()},
            meta={"index": index, **{col: row[col] for col in self._meta_columns}},
            aux={name: encoder.load(row) for name, encoder in self._aux.items()} if self._aux else {},
        )
        for transform in self.transforms:
            sample = transform(sample)
        return Sample(
            inputs={
                name: self._inputs[name].encode(val) if name in self._inputs else val
                for name, val in sample.inputs.items()
            },
            targets={
                name: self._targets[name].encode(val) if name in self._targets else val
                for name, val in sample.targets.items()
            },
            meta=sample.meta,
        )
