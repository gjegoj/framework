"""Dataset sources reading tabular manifests into DataFrames and seeded subset capping."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mlfw.core import CATALOG, Category, ConfigError, DataError, DataSource, Registry

source_registry: Registry[DataSource] = CATALOG.registry(Category.SOURCES)

CAP_SEED = 42
type PathLike = str | Path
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
    if isinstance(max_samples, bool) or not isinstance(max_samples, (int, float)):
        raise ConfigError(
            f"max_samples must be an int >= 1 or a float in (0.0, 1.0], got {max_samples!r}.",
        )
    if isinstance(max_samples, float):
        if not math.isfinite(max_samples) or not (0.0 < max_samples <= 1.0):
            raise ConfigError(f"max_samples as float must be in (0.0, 1.0], got {max_samples!r}.")
        return max_samples
    if max_samples < 1:
        raise ConfigError(f"max_samples as int must be >= 1, got {max_samples!r}.")
    return max_samples


def cap_frame(
    frame: pd.DataFrame,
    max_samples: int | float | None,
    *,
    seed: int = CAP_SEED,
) -> pd.DataFrame:
    """Return a deterministic seeded subsample by row count (`int >= 1`) or fraction (`0 < float <= 1`)."""
    validated = validate_max_samples(max_samples)
    if validated is None or len(frame) == 0:
        return frame.reset_index(drop=True)
    if isinstance(validated, float):
        if validated == 1.0:
            return frame.reset_index(drop=True)
        target_n = max(1, round(len(frame) * validated))
    else:
        target_n = validated
    if len(frame) <= target_n:
        return frame.reset_index(drop=True)
    return frame.sample(n=target_n, random_state=seed).reset_index(drop=True)


@source_registry.register("table")
class TableSource(DataSource):
    """Loads `.csv`, `.tsv`, `.json`, or `.jsonl` manifests into DataFrames."""

    def __init__(
        self,
        path: PathLike | Sequence[PathLike] | Mapping[str, PathLike | Sequence[PathLike]],
        **read_kwargs: Any,
    ) -> None:
        self._read_kwargs = dict(read_kwargs)

        if isinstance(path, Mapping):
            if not path:
                raise ConfigError("TableSource: split path mapping cannot be empty.")
            normalized: dict[str, list[Path]] = {}
            for split_name, split_value in path.items():
                key = str(split_name).strip()
                if not key:
                    raise ConfigError("TableSource: split name in path mapping cannot be empty.")
                normalized[key] = _normalize_path_list(split_value, context=f"TableSource[{key}]")
            self._sources: list[Path] | dict[str, list[Path]] = normalized
        else:
            self._sources = _normalize_path_list(path, context="TableSource")

    def load(self) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Load either one combined DataFrame or pre-split DataFrames keyed by subset name."""
        if isinstance(self._sources, dict):
            return {split_name: self._read_paths(paths) for split_name, paths in self._sources.items()}
        return self._read_paths(self._sources)

    def _read_paths(self, paths: Sequence[Path]) -> pd.DataFrame:
        frames = [self._read_file(file_path) for file_path in paths]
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
