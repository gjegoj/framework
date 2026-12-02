"""Dataset sources reading tabular manifests into DataFrames and seeded subset capping."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from mlfw.core import CATALOG, ConfigError, DataError, DataSource, Registry

source_registry: Registry[DataSource] = CATALOG.registry("sources")

CAP_SEED = 42
type PathLike = str | Path


def _read_csv(file_path: Path, *, sep: str | None, kwargs: dict[str, Any]) -> pd.DataFrame:
    if sep is not None:
        kwargs.setdefault("sep", sep)
    return pd.read_csv(file_path, **kwargs)


def _read_tsv(file_path: Path, *, sep: str | None, kwargs: dict[str, Any]) -> pd.DataFrame:
    kwargs.setdefault("sep", sep if sep is not None else "\t")
    return pd.read_csv(file_path, **kwargs)


def _read_parquet(file_path: Path, *, sep: str | None, kwargs: dict[str, Any]) -> pd.DataFrame:
    del sep
    try:
        return pd.read_parquet(file_path, **kwargs)
    except ImportError as exc:
        raise ConfigError(f"Reading parquet file '{file_path}' requires 'pyarrow' or 'fastparquet'.") from exc


def _read_json(file_path: Path, *, sep: str | None, kwargs: dict[str, Any]) -> pd.DataFrame:
    del sep
    return pd.read_json(file_path, **kwargs)


def _read_jsonl(file_path: Path, *, sep: str | None, kwargs: dict[str, Any]) -> pd.DataFrame:
    del sep
    kwargs.setdefault("lines", True)
    return pd.read_json(file_path, **kwargs)


type _TableReader = Callable[..., pd.DataFrame]

_FORMAT_READERS: dict[str, _TableReader] = {
    ".csv": _read_csv,
    ".tsv": _read_tsv,
    ".parquet": _read_parquet,
    ".json": _read_json,
    ".jsonl": _read_jsonl,
    ".ndjson": _read_jsonl,
}


def _normalize_path_list(value: PathLike | Sequence[PathLike], *, context: str) -> list[Path]:
    if isinstance(value, (str, Path)):
        return [Path(value)]
    if isinstance(value, Sequence):
        paths = [Path(item) for item in value]
        if not paths:
            raise ConfigError(f"{context}: path sequence cannot be empty.")
        return paths
    raise ConfigError(f"{context}: expected path or sequence of paths, got {type(value).__name__}.")


def cap_frame(frame: pd.DataFrame, max_samples: int | None, *, seed: int = CAP_SEED) -> pd.DataFrame:
    """Return a deterministic seeded subsample when `max_samples` is smaller than `frame`."""
    if max_samples is None:
        return frame.reset_index(drop=True)
    if max_samples < 1:
        raise ConfigError(f"max_samples must be >= 1, got {max_samples}.")
    if len(frame) <= max_samples:
        return frame.reset_index(drop=True)
    return frame.sample(n=max_samples, random_state=seed).reset_index(drop=True)


@source_registry.register("table")
class TableSource(DataSource):
    """Loads `.csv`, `.tsv`, `.parquet`, `.json`, or `.jsonl`/`.ndjson` manifests into DataFrames."""

    def __init__(
        self,
        path: PathLike | Sequence[PathLike] | Mapping[str, PathLike | Sequence[PathLike]],
        *,
        sep: str | None = None,
        read_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self._sep = sep
        self._read_kwargs = dict(read_kwargs or {})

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
        suffix = file_path.suffix.lower()
        reader = _FORMAT_READERS.get(suffix)
        if reader is None:
            known = ", ".join(sorted(_FORMAT_READERS))
            raise ConfigError(
                f"Unsupported table file extension '{suffix}' for '{file_path}'; supported: {known}.",
            )
        return reader(file_path, sep=self._sep, kwargs=dict(self._read_kwargs))
