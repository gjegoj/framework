"""Dataset sources reading tabular manifests into DataFrames and seeded subset capping."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mlfw.core import ConfigError, DataError, DataSource
from mlfw.data.registry import source_registry

CAP_SEED = 42
SOURCE_COLUMN = "_source"
type PathLike = str | Path
type SplitSourceValue = PathLike | Sequence[PathLike] | Mapping[str, PathLike | Sequence[PathLike]]
type _TableReader = Callable[[Path, dict[str, Any]], pd.DataFrame]

_FORMAT_READERS: dict[str, _TableReader] = {
    ".csv": lambda path, kw: pd.read_csv(path, **kw),
    ".tsv": lambda path, kw: pd.read_csv(path, **{**{"sep": "\t"}, **kw}),
    ".json": lambda path, kw: pd.read_json(path, **kw),
    ".jsonl": lambda path, kw: pd.read_json(path, **{**{"lines": True}, **kw}),
}


def _coerce_path(value: Any, *, context: str) -> Path:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ConfigError(f"{context}: file path cannot be empty.")
        return Path(stripped)
    if isinstance(value, Path):
        return value
    raise ConfigError(f"{context}: expected path string or Path, got {type(value).__name__}.")


def _normalize_path_list(value: PathLike | Sequence[PathLike], *, context: str) -> list[Path]:
    if isinstance(value, (str, Path)):
        return [_coerce_path(value, context=context)]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if not value:
            raise ConfigError(f"{context}: path sequence cannot be empty.")
        return [_coerce_path(item, context=context) for item in value]
    raise ConfigError(f"{context}: expected path or sequence of paths, got {type(value).__name__}.")


def validate_max_samples(max_samples: int | float | None) -> int | float | None:
    """Validate optional `max_samples`: `None`, integer >= 1, or fraction in `(0.0, 1.0]`."""
    if max_samples is None:
        return None
    if isinstance(max_samples, float):
        if not 0.0 < max_samples <= 1.0:
            raise ConfigError(f"max_samples as float must be in (0.0, 1.0], got {max_samples!r}.")
        return max_samples
    if isinstance(max_samples, int):
        if max_samples < 1:
            raise ConfigError(f"max_samples as int must be >= 1, got {max_samples!r}.")
        return max_samples
    raise ConfigError(f"max_samples must be an int >= 1 or a float in (0.0, 1.0], got {max_samples!r}.")


def _cap_frame_validated(
    frame: pd.DataFrame,
    max_samples: int | float | None,
    *,
    seed: int = CAP_SEED,
) -> pd.DataFrame:
    if max_samples is None or len(frame) == 0:
        return frame.reset_index(drop=True)
    if isinstance(max_samples, float):
        if max_samples == 1.0:
            return frame.reset_index(drop=True)
        target_n = max(1, round(len(frame) * max_samples))
    else:
        target_n = max_samples
    if len(frame) <= target_n:
        return frame.reset_index(drop=True)
    return frame.sample(n=target_n, random_state=seed).reset_index(drop=True)


def cap_frame(
    frame: pd.DataFrame,
    max_samples: int | float | None,
    *,
    seed: int = CAP_SEED,
) -> pd.DataFrame:
    """Return a deterministic seeded subsample by row count (`int >= 1`) or fraction (`0 < float <= 1`)."""
    return _cap_frame_validated(frame, validate_max_samples(max_samples), seed=seed)


def _disambiguate_source_names(paths: Sequence[Path]) -> list[str]:
    stem_groups: dict[tuple[Path, str], int] = {}
    for path in paths:
        key = (path.parent, path.stem)
        stem_groups[key] = stem_groups.get(key, 0) + 1
    leaves = [path.name if stem_groups[(path.parent, path.stem)] > 1 else path.stem for path in paths]
    names = list(leaves)
    if len(set(names)) == len(names):
        return names
    max_depth = max(len(path.parts) for path in paths)
    for depth in range(2, max_depth + 1):
        counts: dict[str, int] = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        if all(count == 1 for count in counts.values()):
            return names
        names = [
            "/".join((*path.parent.parts[-(depth - 1) :], leaf)) if counts[name] > 1 else name
            for path, leaf, name in zip(paths, leaves, names, strict=True)
        ]
    return names


def _normalize_split_sources(value: SplitSourceValue, *, context: str) -> list[tuple[str, Path]]:
    if isinstance(value, Mapping):
        if not value:
            raise ConfigError(f"{context}: named source mapping cannot be empty.")
        entries: list[tuple[str, Path]] = []
        for raw_name, raw_paths in value.items():
            name = str(raw_name).strip()
            if not name:
                raise ConfigError(f"{context}: source name cannot be empty.")
            paths = _normalize_path_list(raw_paths, context=f"{context}[{name}]")
            entries.extend((name, file_path) for file_path in paths)
        return entries
    paths = _normalize_path_list(value, context=context)
    return list(zip(_disambiguate_source_names(paths), paths, strict=True))


@source_registry.register("table")
class TableSource(DataSource):
    """Load tables and pass reader options such as ``dtype`` and ``engine`` directly to pandas.

    Each CSV, TSV, JSON or JSONL file is read separately before concatenation.
    For CSV identifiers with leading zeros, use e.g. ``dtype: {identity: string}``.
    Each row retains its source in ``_source``.
    """

    def __init__(
        self,
        path: PathLike | Sequence[PathLike] | Mapping[str, SplitSourceValue],
        **read_kwargs: Any,
    ) -> None:
        self._read_kwargs = dict(read_kwargs)

        if isinstance(path, Mapping):
            if not path:
                raise ConfigError("TableSource: split path mapping cannot be empty.")
            normalized: dict[str, list[tuple[str, Path]]] = {}
            for split_name, split_value in path.items():
                key = str(split_name).strip()
                if not key:
                    raise ConfigError("TableSource: split name in path mapping cannot be empty.")
                normalized[key] = _normalize_split_sources(split_value, context=f"TableSource[{key}]")
            self._sources: list[tuple[str, Path]] | dict[str, list[tuple[str, Path]]] = normalized
        else:
            self._sources = _normalize_split_sources(path, context="TableSource")

    def load(self) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Load either one combined DataFrame or pre-split DataFrames keyed by subset name."""
        if isinstance(self._sources, dict):
            return {split_name: self._read_sources(entries) for split_name, entries in self._sources.items()}
        return self._read_sources(self._sources)

    def _read_sources(self, entries: Sequence[tuple[str, Path]]) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for source_name, file_path in entries:
            frame = self._read_file(file_path)
            if SOURCE_COLUMN not in frame.columns:
                frame = frame.assign(**{SOURCE_COLUMN: source_name})
            frames.append(frame)
        return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)

    def _read_file(self, file_path: Path) -> pd.DataFrame:
        if not file_path.exists():
            raise DataError(f"Table source file does not exist: '{file_path}'.")
        if not file_path.is_file():
            raise DataError(f"Table source path is not a file: '{file_path}'.")
        suffix = file_path.suffix.lower()
        reader = _FORMAT_READERS.get(suffix)
        if reader is None:
            known = ", ".join(sorted(_FORMAT_READERS))
            raise ConfigError(
                f"Unsupported table file extension '{suffix}' for '{file_path}'; supported: {known}.",
            )
        try:
            return reader(file_path, dict(self._read_kwargs))
        except TypeError as exc:
            raise ConfigError(f"Invalid read kwargs for '{file_path}': {exc}") from exc
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
            raise DataError(f"Failed to read table '{file_path}': {exc}") from exc
