"""Class vocabulary resolution and lookup helpers shared by classification, multilabel, and mask encoders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from mlfw.core import ConfigError, DataError

type ClassVocabulary = Sequence[str] | Mapping[int, str] | str | Path


def _load_classes_from_file(path: Path, *, context: str) -> list[str]:
    if not path.is_file():
        raise DataError(f"{context}: class file does not exist or is not a file: '{path}'.")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError(f"{context}: failed to read class file '{path}': {exc}") from exc
    return [line.strip() for line in text.splitlines() if line.strip()]


def _extract_mapping_classes(mapping: Mapping[Any, Any], *, context: str) -> list[str]:
    by_index: dict[int, str] = {}
    for raw_key, raw_name in mapping.items():
        if type(raw_key) is int:
            idx = raw_key
        elif isinstance(raw_key, str) and raw_key.strip().isdecimal():
            idx = int(raw_key.strip())
        else:
            raise ConfigError(f"{context}: class mapping keys must be non-negative integers, got {raw_key!r}.")
        if idx in by_index:
            raise ConfigError(f"{context}: duplicate class index {idx} in class mapping.")
        by_index[idx] = str(raw_name).strip()
    if not by_index:
        raise ConfigError(f"{context}: classes cannot be empty.")
    expected = list(range(len(by_index)))
    if sorted(by_index) != expected:
        raise ConfigError(
            f"{context}: class mapping indices must be contiguous 0..{len(by_index) - 1}, got {sorted(by_index)}.",
        )
    return [by_index[i] for i in expected]


def _extract_class_names(classes: ClassVocabulary, *, context: str) -> list[str]:
    if isinstance(classes, str):
        stripped = classes.strip()
        if not stripped:
            raise ConfigError(f"{context}: class file path cannot be empty.")
        return _load_classes_from_file(Path(stripped), context=context)
    if isinstance(classes, Path):
        return _load_classes_from_file(classes, context=context)
    if isinstance(classes, Mapping):
        return _extract_mapping_classes(classes, context=context)
    if isinstance(classes, Sequence) and not isinstance(classes, (bytes, bytearray)):
        return [str(name).strip() for name in classes]
    raise ConfigError(
        f"{context}: classes must be a sequence, index mapping, or file path, got {type(classes).__name__}.",
    )


def resolve_classes(classes: ClassVocabulary, *, context: str, min_classes: int = 1) -> tuple[str, ...]:
    """Resolve an explicit class vocabulary from a list, ``{index: name}`` mapping, or ``.txt`` file.

    Args:
        classes (Sequence[str] | Mapping[int, str] | str | Path): Ordered class names, contiguous ``0..N-1`` index
            mapping, or path to a text file with one class name per line.
        context (str): Caller prefix for error messages.
        min_classes (int): Minimum required number of classes. Defaults to ``1``.

    Returns:
        tuple[str, ...]: Stripped, unique class names ordered by class index.

    Raises:
        ConfigError: If the vocabulary is empty, below ``min_classes``, has blank/duplicate names, or non-contiguous
            mapping indices.
        DataError: If a class file does not exist or cannot be read.
    """
    names = _extract_class_names(classes, context=context)
    if not names:
        raise ConfigError(f"{context}: classes cannot be empty.")
    if len(names) < min_classes:
        raise ConfigError(f"{context}: 'classes' must declare at least {min_classes} classes, got {len(names)}.")
    if any(not name for name in names):
        raise ConfigError(f"{context}: class names cannot be empty.")
    if len(set(names)) != len(names):
        raise ConfigError(f"{context}: classes contain duplicates.")
    return tuple(names)


def build_class_lookup(classes: tuple[str, ...], *, context: str) -> dict[str, int]:
    """Map class names and their stringified indices (``'0'``, ``'1'``, ...) to class indices.

    Refuses vocabularies where a class name spells another class's integer index, because table cells may use either
    spelling.
    """
    ambiguous = [
        f"{idx}: {name!r}"
        for idx, name in enumerate(classes)
        if name.isdecimal() and 0 <= int(name) < len(classes) and int(name) != idx
    ]
    if ambiguous:
        raise ConfigError(
            f"{context}: class name cannot spell another class's index ({', '.join(ambiguous)}).",
        )
    return {name: idx for idx, name in enumerate(classes)} | {str(idx): idx for idx in range(len(classes))}


def lookup_class(label: str, lookup: Mapping[str, int], *, classes: tuple[str, ...], context: str) -> int:
    """Resolve one normalized label string to its integer class index or raise ``DataError``."""
    idx = lookup.get(label)
    if idx is None:
        raise DataError(f"{context}: unknown class '{label}'; expected one of {list(classes)}.")
    return idx


def raise_unknown_classes(unknown: set[str], *, classes: tuple[str, ...], column: str, context: str) -> NoReturn:
    """Raise an actionable ``DataError`` summarizing up to five unknown class values in ``column``."""
    sample = ", ".join(repr(item) for item in sorted(unknown)[:5])
    suffix = ", ..." if len(unknown) > 5 else ""
    raise DataError(
        f"{context}: unknown class(es) {sample}{suffix} in column '{column}'; expected one of {list(classes)}.",
    )
