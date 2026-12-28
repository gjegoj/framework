"""Dataset, sample, image, and field schema entities for mlviz."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

import numpy as np
from PIL import Image as PilImage

from mlviz.labels import Classification, Classifications, Label, Segmentation
from mlviz.palette import field_palette

type Scalar = bool | int | float | str


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string; got {value!r}.")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class Image:
    """RGB image pixels ready for display with an optional source reference.

    Args:
        pixels (np.ndarray): ``uint8`` array of shape ``[H, W, 3]`` in RGB channel order.
        source (str | None): Optional file path or URL where the image originated.
    """

    pixels: np.ndarray
    source: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.pixels, np.ndarray)
            or self.pixels.dtype != np.uint8
            or self.pixels.ndim != 3
            or self.pixels.shape[2] != 3
        ):
            shape_info = getattr(self.pixels, "shape", None)
            dtype_info = getattr(self.pixels, "dtype", type(self.pixels).__name__)
            raise ValueError(f"Image.pixels must be uint8 [H, W, 3]; got dtype={dtype_info}, shape={shape_info}.")
        if self.pixels.shape[0] <= 0 or self.pixels.shape[1] <= 0:
            raise ValueError(f"Image.pixels must have non-zero dimensions; got {self.pixels.shape}.")
        if self.source is not None:
            _require_non_empty_str(self.source, "Image.source")

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return int(self.pixels.shape[1])

    @property
    def size(self) -> tuple[int, int]:
        """Image ``(width, height)`` tuple matching Pillow conventions."""
        return self.width, self.height

    @classmethod
    def from_path(cls, path: str | Path, *, source: str | None = None) -> Image:
        """Load an image file from disk and convert it to RGB ``uint8``.

        Args:
            path (str | Path): Filesystem path readable by Pillow.
            source (str | None): Override displayed source string; defaults to ``str(path)``.
        """
        with PilImage.open(path) as loaded:
            rgb = loaded.convert("RGB")
            pixels = np.asarray(rgb, dtype=np.uint8)
        return cls(pixels=pixels, source=str(path) if source is None else source)


@dataclass(frozen=True, slots=True)
class FieldSchema:
    """Optional display schema for a named sample field.

    Args:
        classes (tuple[str, ...]): Full class vocabulary so colors stay stable across subsets.
        group (str | None): Optional UI group label (for example, a task name).
        palette_key (str | None): Shared palette key so related fields (such as ground truth and
            prediction) receive identical class colors.
    """

    classes: tuple[str, ...] = ()
    group: str | None = None
    palette_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.classes, tuple):
            raise TypeError(f"FieldSchema.classes must be a tuple; got {type(self.classes).__name__}.")
        for index, name in enumerate(self.classes):
            _require_non_empty_str(name, f"FieldSchema.classes[{index}]")
        if self.group is not None:
            _require_non_empty_str(self.group, "FieldSchema.group")
        if self.palette_key is not None:
            _require_non_empty_str(self.palette_key, "FieldSchema.palette_key")


@dataclass(slots=True)
class Sample:
    """One visual item carrying an image, named label fields, scalar metadata, and tags.

    Args:
        image (Image): RGB image to display.
        fields (dict[str, Label]): Arbitrary named annotations (for example ``"ground_truth"``,
            ``"prediction"``, ``"teacher"``).
        metadata (dict[str, Scalar]): Filterable and sortable scalar attributes such as IoU or MAE.
        tags (tuple[str, ...]): Optional categorical tags; duplicates are removed preserving order.
        id (str | None): Optional sample identifier for search and display.
    """

    image: Image
    fields: dict[str, Label] = field(default_factory=dict)
    metadata: dict[str, Scalar] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, Image):
            raise TypeError(f"Sample.image must be an Image; got {type(self.image).__name__}.")
        if not isinstance(self.fields, Mapping):
            raise TypeError(f"Sample.fields must be a mapping; got {type(self.fields).__name__}.")
        for name, label in self.fields.items():
            _require_non_empty_str(name, "Sample field name")
            if not isinstance(label, Label):
                raise TypeError(f"Sample.fields[{name!r}] must be a Label; got {type(label).__name__}.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"Sample.metadata must be a mapping; got {type(self.metadata).__name__}.")
        for key, value in self.metadata.items():
            _require_non_empty_str(key, "Sample metadata key")
            if not isinstance(value, (bool, int, float, str)):
                raise TypeError(f"Sample.metadata[{key!r}] must be a scalar; got {type(value).__name__}.")
        if not isinstance(self.tags, tuple):
            raise TypeError(f"Sample.tags must be a tuple; got {type(self.tags).__name__}.")
        for index, tag in enumerate(self.tags):
            _require_non_empty_str(tag, f"Sample.tags[{index}]")
        self.tags = tuple(dict.fromkeys(self.tags))
        if self.id is not None:
            _require_non_empty_str(self.id, "Sample.id")


@dataclass(slots=True)
class Dataset:
    """In-memory collection of ``Sample`` items with optional per-field display schema.

    Args:
        name (str): Human-readable dataset title.
        samples (list[Sample]): Ordered samples in the dataset.
        schema (dict[str, FieldSchema]): Optional schema keyed by field name.
    """

    name: str = "dataset"
    samples: list[Sample] = field(default_factory=list)
    schema: dict[str, FieldSchema] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "Dataset.name")
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, Sample):
                raise TypeError(f"Dataset.samples[{index}] must be a Sample; got {type(sample).__name__}.")
        for field_name, field_schema in self.schema.items():
            _require_non_empty_str(field_name, "Dataset schema field name")
            if not isinstance(field_schema, FieldSchema):
                raise TypeError(
                    f"Dataset.schema[{field_name!r}] must be a FieldSchema; got {type(field_schema).__name__}."
                )

    def add(self, sample: Sample) -> None:
        """Append one validated ``Sample`` to the dataset."""
        if not isinstance(sample, Sample):
            raise TypeError(f"sample must be a Sample; got {type(sample).__name__}.")
        self.samples.append(sample)

    def extend(self, samples: Iterable[Sample]) -> None:
        """Append multiple validated ``Sample`` items to the dataset."""
        for sample in samples:
            self.add(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    @overload
    def __getitem__(self, index: int) -> Sample: ...

    @overload
    def __getitem__(self, index: slice) -> list[Sample]: ...

    def __getitem__(self, index: int | slice) -> Sample | list[Sample]:
        return self.samples[index]

    def field_names(self) -> tuple[str, ...]:
        """Return schema field names first, followed by any extra names seen on samples."""
        seen: dict[str, None] = {name: None for name in self.schema}
        for sample in self.samples:
            for name in sample.fields:
                seen.setdefault(name, None)
        return tuple(seen)

    def field_classes(self, field_name: str) -> tuple[str, ...]:
        """Return sorted unique class names declared in schema or observed on ``field_name``."""
        classes: set[str] = set()
        field_schema = self.schema.get(field_name)
        if field_schema is not None:
            classes.update(field_schema.classes)
        for sample in self.samples:
            label = sample.fields.get(field_name)
            if isinstance(label, Classification):
                classes.add(label.label)
            elif isinstance(label, Classifications):
                classes.update(item.label for item in label.classifications)
            elif isinstance(label, Segmentation):
                classes.update(label.masks)
        return tuple(sorted(classes))

    def resolve_palettes(self) -> dict[str, dict[str, str]]:
        """Build deterministic palettes per categorical field, sharing keys when declared.

        Fields that share the same ``FieldSchema.palette_key`` (or fall back to their own field
        name) receive a single palette computed from the union of their class vocabularies.
        """
        grouped_fields: dict[str, list[str]] = {}
        grouped_classes: dict[str, set[str]] = {}
        for name in self.field_names():
            field_schema = self.schema.get(name)
            effective_key = field_schema.palette_key if field_schema and field_schema.palette_key else name
            grouped_fields.setdefault(effective_key, []).append(name)
            grouped_classes.setdefault(effective_key, set()).update(self.field_classes(name))

        palettes: dict[str, dict[str, str]] = {}
        for key, names in grouped_fields.items():
            combined = grouped_classes[key]
            if not combined:
                continue
            shared = field_palette(key, sorted(combined))
            for name in names:
                palettes[name] = dict(shared)
        return palettes

    def tag_names(self) -> tuple[str, ...]:
        """Return sorted unique tags across all samples."""
        return tuple(sorted({tag for sample in self.samples for tag in sample.tags}))

    def metadata_keys(self) -> tuple[str, ...]:
        """Return unique metadata keys in first-seen order."""
        seen: dict[str, None] = {}
        for sample in self.samples:
            for key in sample.metadata:
                seen.setdefault(key, None)
        return tuple(seen)
