"""Read-only mmap file cache for sharing image bytes or decoded arrays across DataLoader workers."""

from __future__ import annotations

import itertools
import math
import mmap
import os
import tempfile
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from mlfw.core import ConfigError, DataError
from mlfw.data.columns import read_cell
from mlfw.data.dataset import BuiltinFileEncoder, TableDataset
from mlfw.data.encoders.base import _resolve_path
from mlfw.data.encoders.image import ImageEncoder

type CacheMode = Literal["bytes", "decoded"]
type _ActiveSplit = tuple[str, TableDataset, tuple[tuple[str, BuiltinFileEncoder], ...]]
type _RawFieldEntry = tuple[str, Mapping[str, Any], BuiltinFileEncoder]
type _IndexEntry = tuple[int, int, tuple[int, ...], int]
type _Payload = bytes | np.ndarray[Any, Any] | None

_META_DTYPE = np.dtype(
    [
        ("offset", "<i8"),
        ("nbytes", "<i8"),
        ("shape", "<i4", (3,)),
        ("ndim", "<u1"),
        ("dtype_id", "<u1"),
    ],
)
_MAX_NDIM = 3
_MAX_DTYPE_IDS = 256
_INT32_MAX = 2**31 - 1


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Summary of one mmap cache warming pass."""

    mode: CacheMode
    files: int
    used_bytes: int
    index_bytes: int
    capacity_bytes: int
    budget_reached: bool
    elapsed_s: float
    path: Path | None

    def summary(self) -> str:
        """Format a single-line summary distinguishing full coverage from budget cutoff."""
        if self.files == 0:
            reason = "first file exceeds budget" if self.budget_reached else "no eligible files"
            return f"File cache (mode={self.mode}): 0 files ({reason}), budget {_format_bytes(self.capacity_bytes)}"
        location = str(self.path.parent) if self.path is not None else "none"
        suffix = " [stopped at budget]" if self.budget_reached else ""
        return (
            f"File cache (mode={self.mode}): {self.files} files, "
            f"{_format_bytes(self.used_bytes)} (index {_format_bytes(self.index_bytes)}), "
            f"budget {_format_bytes(self.capacity_bytes)}, "
            f"dir={location}, {self.elapsed_s:.2f}s{suffix}"
        )


@dataclass(frozen=True, slots=True)
class _CacheLayout:
    """Compact picklable description of one finalized mmap cache file."""

    path: Path
    file_size: int
    mode: CacheMode
    keys_offset: int
    meta_offset: int
    count: int
    key_width: int
    dtype_table: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _StoredRecord:
    key_bytes: bytes
    offset: int
    nbytes: int
    shape: tuple[int, int, int]
    ndim: int
    dtype_id: int


@dataclass(frozen=True, slots=True)
class _PendingEntry:
    key_bytes: bytes
    context: str
    future: Future[_Payload]


def _align8(value: int) -> int:
    return (value + 7) & ~7


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / 1024**3:.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / 1024**2:.2f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _encoder_flags(encoder: BuiltinFileEncoder) -> int:
    return encoder._flags if isinstance(encoder, ImageEncoder) else cv2.IMREAD_UNCHANGED


def _encode_key(path: Path, flags: int, mode: CacheMode) -> bytes:
    if mode == "bytes":
        return str(path).encode()
    return f"{flags}:{path}".encode()


def _read_raw_bytes(path: Path, *, context: str, max_payload_bytes: int) -> bytes | None:
    """Read raw file bytes after checking size bounds; wrap source I/O errors as ``DataError``."""
    try:
        size = path.stat().st_size
        if size == 0:
            raise DataError(f"{context}: image file is empty: '{path}'.")
        if size > max_payload_bytes:
            return None
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise DataError(f"{context}: file does not exist: '{path}'.") from exc
    except OSError as exc:
        raise DataError(f"{context}: Could not read file: '{path}': {exc}") from exc
    if not raw:
        raise DataError(f"{context}: image file is empty: '{path}'.")
    return raw


def _decode_bytes_slice(
    mm: mmap.mmap,
    *,
    offset: int,
    nbytes: int,
    flags: int,
    path: Path,
) -> np.ndarray[Any, Any]:
    """Decode raw bytes from ``mm`` without retaining any buffer view on return or exception."""
    if nbytes <= 0:
        raise DataError(f"Could not decode image file: '{path}'.")
    buf: np.ndarray[Any, Any] | None = None
    try:
        buf = np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=offset)
        image = cv2.imdecode(buf, flags)
    except cv2.error as exc:
        raise DataError(f"Could not decode image file: '{path}': {exc}") from exc
    finally:
        buf = None
    if image is None:
        raise DataError(f"Could not decode image file: '{path}'.")
    return image


def _copy_array_slice(
    mm: mmap.mmap,
    *,
    offset: int,
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
) -> np.ndarray[Any, Any]:
    view: np.ndarray[Any, Any] | None = None
    try:
        view = np.frombuffer(mm, dtype=dtype, count=math.prod(shape), offset=offset).reshape(shape)
        return np.array(view, copy=True)
    finally:
        view = None


class _MmapReader:
    """Module-level picklable reader opening a private read-only mmap per process PID."""

    def __init__(self, layout: _CacheLayout) -> None:
        self._layout = layout
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self._pid: int = -1
        self._mmap: mmap.mmap | None = None
        self._keys: np.ndarray[Any, Any] | None = None
        self._meta: np.ndarray[Any, Any] | None = None
        self._dtypes: tuple[np.dtype[Any], ...] = tuple(np.dtype(name) for name in self._layout.dtype_table)

    def __getstate__(self) -> _CacheLayout:
        return self._layout

    def __setstate__(self, layout: _CacheLayout) -> None:
        self._layout = layout
        self._init_runtime_state()

    def _ensure_open(self) -> None:
        current_pid = os.getpid()
        if self._mmap is not None and self._pid == current_pid:
            return
        self.close()
        layout = self._layout
        try:
            with layout.path.open("rb") as handle:
                mm = mmap.mmap(handle.fileno(), layout.file_size, access=mmap.ACCESS_READ)
        except (OSError, ValueError) as exc:
            raise DataError(f"Could not open cache file '{layout.path}': {exc}") from exc
        self._mmap = mm
        self._keys = np.frombuffer(mm, dtype=f"S{layout.key_width}", count=layout.count, offset=layout.keys_offset)
        self._meta = np.frombuffer(mm, dtype=_META_DTYPE, count=layout.count, offset=layout.meta_offset)
        self._pid = current_pid

    def _lookup_entry(self, key_bytes: bytes) -> _IndexEntry | None:
        layout = self._layout
        if len(key_bytes) > layout.key_width:
            return None
        self._ensure_open()
        assert self._keys is not None and self._meta is not None
        idx = int(self._keys.searchsorted(key_bytes))
        if idx >= layout.count or bytes(self._keys[idx]) != key_bytes:
            return None
        record = self._meta[idx]
        offset = int(record["offset"])
        nbytes = int(record["nbytes"])
        ndim = int(record["ndim"])
        shape = tuple(int(dim) for dim in record["shape"][:ndim])
        dtype_id = int(record["dtype_id"])
        return offset, nbytes, shape, dtype_id

    def close(self) -> None:
        """Drop NumPy buffer views before closing the read-only mmap."""
        self._keys = None
        self._meta = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        self._pid = -1

    def __call__(self, path: Path, flags: int) -> np.ndarray[Any, Any] | None:
        entry = self._lookup_entry(_encode_key(path, flags, self._layout.mode))
        if entry is None:
            return None
        assert self._mmap is not None
        offset, nbytes, shape, dtype_id = entry
        if self._layout.mode == "bytes":
            return _decode_bytes_slice(self._mmap, offset=offset, nbytes=nbytes, flags=flags, path=path)
        return _copy_array_slice(self._mmap, offset=offset, shape=shape, dtype=self._dtypes[dtype_id])


def _validate_cache_options(*, mode: CacheMode, max_bytes: int, workers: int) -> None:
    if mode not in ("bytes", "decoded"):
        raise ConfigError(f"File cache mode must be 'bytes' or 'decoded', got {mode!r}.")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ConfigError(f"File cache max_bytes must be a positive int, got {max_bytes!r}.")
    if type(workers) is not int or workers < 1:
        raise ConfigError(f"File cache workers must be an int >= 1, got {workers!r}.")


def _resolve_active_splits(datasets: Mapping[str, TableDataset], splits: Sequence[str]) -> list[_ActiveSplit]:
    active: list[_ActiveSplit] = []
    for split_name in splits:
        dataset = datasets.get(split_name)
        if dataset is None or len(dataset) == 0:
            continue
        fields = dataset.file_fields()
        if fields:
            active.append((split_name, dataset, fields))
    return active


def _iter_raw_entries(active: Sequence[_ActiveSplit]) -> Iterator[_RawFieldEntry]:
    for _split_name, dataset, fields in active:
        columns = dataset.columns
        for row_idx in range(len(dataset)):
            for col, encoder in fields:
                row = {col: columns[col][row_idx]} if col in columns else {}
                yield col, row, encoder


def _write_zero_pad(handle: Any, pad: int) -> None:
    if pad > 0:
        handle.write(b"\x00" * pad)


def _validate_decoded_array(array: np.ndarray[Any, Any], context: str) -> np.ndarray[Any, Any]:
    arr = np.ascontiguousarray(array)
    if arr.ndim == 0 or arr.ndim > _MAX_NDIM:
        raise DataError(f"{context}: cached array must have 1..{_MAX_NDIM} dimensions, got shape {arr.shape}.")
    if any(dim > _INT32_MAX for dim in arr.shape):
        raise DataError(f"{context}: cached array shape {arr.shape} exceeds int32 index limit.")
    return arr


def _write_index(handle: Any, records: list[_StoredRecord], *, key_width: int) -> tuple[int, int, int]:
    """Append sorted keys and aligned metadata table; return ``(keys_offset, meta_offset, file_size)``."""
    records.sort(key=lambda rec: rec.key_bytes)
    keys_offset = handle.tell()
    keys_arr = np.array([rec.key_bytes for rec in records], dtype=f"S{key_width}")
    handle.write(memoryview(keys_arr).cast("B"))
    _write_zero_pad(handle, _align8(handle.tell()) - handle.tell())
    meta_offset = handle.tell()
    meta_arr = np.empty(len(records), dtype=_META_DTYPE)
    for idx, rec in enumerate(records):
        meta_arr[idx]["offset"] = rec.offset
        meta_arr[idx]["nbytes"] = rec.nbytes
        meta_arr[idx]["shape"] = rec.shape
        meta_arr[idx]["ndim"] = rec.ndim
        meta_arr[idx]["dtype_id"] = rec.dtype_id
    handle.write(memoryview(meta_arr).cast("B"))
    handle.flush()
    return keys_offset, meta_offset, handle.tell()


class _CacheWriter:
    """Short-lived single-writer owning warming state so it drops completely before ``yield``."""

    def __init__(
        self,
        tmp: Any,
        *,
        mode: CacheMode,
        max_bytes: int,
        total_work: int,
        on_progress: Callable[[int, int], None] | None,
    ) -> None:
        self._tmp = tmp
        self._mode = mode
        self._align_payload = mode == "decoded"
        self._min_payload = 1 if mode == "bytes" else 0
        self._max_bytes = max_bytes
        self._total_work = total_work
        self._on_progress = on_progress
        self._records: list[_StoredRecord] = []
        self._seen: set[bytes] = set()
        self._dtype_to_id: dict[str, int] = {}
        self._data_bytes = 0
        self._key_width = 0
        self._processed = 0

    def _max_payload_bytes(self, *, count: int, key_width: int) -> int:
        offset = _align8(self._data_bytes) if self._align_payload else self._data_bytes
        aligned_limit = (self._max_bytes - count * _META_DTYPE.itemsize) & ~7
        return aligned_limit - offset - count * key_width

    def _advance_progress(self) -> None:
        self._processed += 1
        if self._on_progress is not None:
            try:
                self._on_progress(self._processed, self._total_work)
            except OSError as exc:
                raise RuntimeError(f"File cache progress callback failed: {exc}") from exc

    def _register_dtype(self, dtype_str: str) -> int:
        dtype_id = self._dtype_to_id.get(dtype_str)
        if dtype_id is not None:
            return dtype_id
        if len(self._dtype_to_id) >= _MAX_DTYPE_IDS:
            raise DataError(f"File cache supports at most {_MAX_DTYPE_IDS} distinct dtypes.")
        dtype_id = len(self._dtype_to_id)
        self._dtype_to_id[dtype_str] = dtype_id
        return dtype_id

    def _prepare_batch(
        self,
        pool: ThreadPoolExecutor,
        fields: Sequence[_RawFieldEntry],
    ) -> tuple[list[_PendingEntry | None], ConfigError | DataError | None]:
        pending: list[_PendingEntry | None] = []
        queued = 0
        running_key_width = self._key_width

        for col, row, encoder in fields:
            try:
                cell_value = read_cell(row, col, context=encoder._context)
            except (ConfigError, DataError) as exc:
                return pending, exc
            path = _resolve_path(cell_value, encoder.root_dir)
            key_bytes = _encode_key(path, _encoder_flags(encoder), self._mode)
            if key_bytes in self._seen:
                pending.append(None)
                continue
            queued += 1
            running_key_width = max(running_key_width, len(key_bytes))
            max_payload = self._max_payload_bytes(count=len(self._records) + queued, key_width=running_key_width)
            if max_payload < self._min_payload:
                return pending, None
            self._seen.add(key_bytes)
            future: Future[_Payload] = (
                pool.submit(encoder.load, row)
                if self._mode == "decoded"
                else pool.submit(_read_raw_bytes, path, context=encoder._context, max_payload_bytes=max_payload)
            )
            pending.append(_PendingEntry(key_bytes=key_bytes, context=encoder._context, future=future))
        return pending, None

    def _write_entry(self, slot: _PendingEntry, payload: _Payload, *, max_payload: int) -> _StoredRecord | None:
        if payload is None:
            return None
        if self._mode == "bytes":
            assert isinstance(payload, bytes)
            nbytes = len(payload)
            if nbytes > max_payload:
                return None
            offset = self._data_bytes
            self._tmp.write(payload)
            self._data_bytes = offset + nbytes
            return _StoredRecord(slot.key_bytes, offset, nbytes, (0, 0, 0), 0, 0)

        assert isinstance(payload, np.ndarray)
        arr = _validate_decoded_array(payload, slot.context)
        dtype_id = self._register_dtype(arr.dtype.str)
        nbytes = int(arr.nbytes)
        if nbytes > max_payload:
            return None
        offset = _align8(self._data_bytes)
        _write_zero_pad(self._tmp, offset - self._data_bytes)
        if nbytes > 0:
            self._tmp.write(memoryview(arr).cast("B"))
        self._data_bytes = offset + nbytes
        padded_shape = (
            int(arr.shape[0]),
            int(arr.shape[1]) if arr.ndim >= 2 else 0,
            int(arr.shape[2]) if arr.ndim >= 3 else 0,
        )
        return _StoredRecord(slot.key_bytes, offset, nbytes, padded_shape, arr.ndim, dtype_id)

    def write_batch(self, pool: ThreadPoolExecutor, fields: Sequence[_RawFieldEntry]) -> bool:
        """Read and append one bounded batch in exact field order; return ``False`` when stopped at budget."""
        pending, row_error = self._prepare_batch(pool, fields)
        for entry in pending:
            if entry is None:
                self._advance_progress()
                continue
            new_count = len(self._records) + 1
            new_key_width = max(self._key_width, len(entry.key_bytes))
            max_payload = self._max_payload_bytes(count=new_count, key_width=new_key_width)
            if max_payload < self._min_payload:
                return False
            record = self._write_entry(entry, entry.future.result(), max_payload=max_payload)
            if record is None:
                return False
            self._key_width = new_key_width
            self._records.append(record)
            self._advance_progress()
        if row_error is not None:
            raise row_error
        return len(pending) == len(fields)

    def finalize(self, *, budget_reached: bool, started: float) -> tuple[_CacheLayout | None, CacheStats]:
        """Write the trailing sorted index, close the temp handle, and return reader layout + stats."""
        if not self._records:
            self._tmp.close()
            return None, CacheStats(
                mode=self._mode,
                files=0,
                used_bytes=0,
                index_bytes=0,
                capacity_bytes=self._max_bytes,
                budget_reached=budget_reached,
                elapsed_s=time.perf_counter() - started,
                path=None,
            )

        cache_path = Path(self._tmp.name)
        keys_offset, meta_offset, file_size = _write_index(self._tmp, self._records, key_width=self._key_width)
        self._tmp.close()
        layout = _CacheLayout(
            path=cache_path,
            file_size=file_size,
            mode=self._mode,
            keys_offset=keys_offset,
            meta_offset=meta_offset,
            count=len(self._records),
            key_width=self._key_width,
            dtype_table=tuple(self._dtype_to_id),
        )
        stats = CacheStats(
            mode=self._mode,
            files=len(self._records),
            used_bytes=file_size,
            index_bytes=file_size - self._data_bytes,
            capacity_bytes=self._max_bytes,
            budget_reached=budget_reached,
            elapsed_s=time.perf_counter() - started,
            path=cache_path,
        )
        return layout, stats


def _build_cache_file(
    tmp: Any,
    active: Sequence[_ActiveSplit],
    *,
    mode: CacheMode,
    max_bytes: int,
    workers: int,
    started: float,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[_CacheLayout | None, CacheStats]:
    total_work = sum(len(ds) * len(fields) for _, ds, fields in active)
    writer = _CacheWriter(tmp, mode=mode, max_bytes=max_bytes, total_work=total_work, on_progress=on_progress)
    budget_reached = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fields in itertools.batched(_iter_raw_entries(active), workers, strict=False):
            if not writer.write_batch(pool, fields):
                budget_reached = True
                break
    return writer.finalize(budget_reached=budget_reached, started=started)


@contextmanager
def cached_dataset_files(
    datasets: Mapping[str, TableDataset],
    *,
    splits: Sequence[str],
    mode: CacheMode,
    max_bytes: int,
    workers: int = 8,
    cache_dir: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Generator[CacheStats]:
    """Warm a single read-only mmap cache file for selected splits and restore encoders on exit.

    Args:
        datasets (Mapping[str, TableDataset]): Split datasets keyed by split name.
        splits (Sequence[str]): Ordered split names defining warming priority.
        mode (CacheMode): Storage mode (``'bytes'`` or ``'decoded'``).
        max_bytes (int): Hard upper bound in bytes for the cache file including its binary index.
        workers (int): Reader thread count used during warming. Defaults to ``8``.
        cache_dir (Path | None): Optional directory for the temporary mmap file.
        on_progress (Callable[[int, int], None] | None): Optional ``(processed, total)`` callback.
    """
    _validate_cache_options(mode=mode, max_bytes=max_bytes, workers=workers)
    active = _resolve_active_splits(datasets, splits)
    if not active:
        yield CacheStats(
            mode=mode,
            files=0,
            used_bytes=0,
            index_bytes=0,
            capacity_bytes=max_bytes,
            budget_reached=False,
            elapsed_s=0.0,
            path=None,
        )
        return

    started = time.perf_counter()
    target_dir_label = str(cache_dir) if cache_dir is not None else tempfile.gettempdir()

    with ExitStack() as owner_stack:
        try:
            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = owner_stack.enter_context(
                tempfile.NamedTemporaryFile(
                    dir=cache_dir,
                    prefix="mlfw-cache-",
                    delete=True,
                    delete_on_close=False,
                ),
            )
            layout, stats = _build_cache_file(
                tmp,
                active,
                mode=mode,
                max_bytes=max_bytes,
                workers=workers,
                started=started,
                on_progress=on_progress,
            )
        except OSError as exc:
            raise DataError(
                f"File cache failed to write in '{target_dir_label}' (budget {_format_bytes(max_bytes)}): {exc}",
            ) from exc

        if layout is None:
            owner_stack.close()
        else:
            reader = _MmapReader(layout)
            owner_stack.callback(reader.close)
            for _split_name, dataset, _fields in active:
                owner_stack.enter_context(dataset.use_file_reader(reader))

        yield stats
