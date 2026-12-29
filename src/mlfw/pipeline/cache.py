"""Pipeline adapter wiring experiment config, DDP budget division, and Rich progress to mmap cache."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager

from rich import get_console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from mlfw.config import ExperimentConfig
from mlfw.core import ConfigError, Stage
from mlfw.data import PreparedData
from mlfw.data.cache import CacheStats, cached_dataset_files
from mlfw.pipeline.logging import global_rank

log = logging.getLogger(__name__)


def _local_world_size(num_devices: int) -> int:
    if type(num_devices) is not int or num_devices < 1:
        raise ConfigError(f"Expected num_devices to be an int >= 1, got {num_devices!r}.")
    raw_env = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    if not raw_env:
        return num_devices
    try:
        env_ranks = int(raw_env)
    except ValueError as exc:
        raise ConfigError(f"LOCAL_WORLD_SIZE must be a positive integer, got {raw_env!r}.") from exc
    if env_ranks < 1:
        raise ConfigError(f"LOCAL_WORLD_SIZE must be a positive integer, got {raw_env!r}.")
    return max(num_devices, env_ranks)


@contextmanager
def _cache_progress(splits: Sequence[Stage]) -> Generator[Callable[[int, int], None] | None, None, None]:
    console = get_console()
    if global_rank() != 0 or not console.is_terminal:
        yield None
        return
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task_id = progress.add_task(f"Caching {', '.join(str(s) for s in splits)}", total=None)
        yield lambda done, total: progress.update(task_id, completed=done, total=total)


@contextmanager
def cached_files(
    config: ExperimentConfig,
    prepared: PreparedData,
    *,
    num_devices: int = 1,
) -> Generator[CacheStats | None, None, None]:
    """Warm and attach the configured mmap file cache for one training session, or no-op when disabled.

    Custom loops using ``DataLoader(..., persistent_workers=True)`` must enter this context before
    the first ``iter(loader)`` and create a new loader for any subsequent session; already-running
    workers retain their own open mmap until shut down.
    """
    cache_cfg = config.data.cache
    if cache_cfg is None:
        yield None
        return

    selected_splits = tuple(
        stage
        for stage in cache_cfg.splits
        if stage in prepared.datasets and (stage is not Stage.TEST or config.run.test)
    )
    if not selected_splits:
        log.info("File cache skipped: none of configured splits %s are active.", [str(s) for s in cache_cfg.splits])
        yield None
        return

    ranks_per_node = _local_world_size(num_devices)
    max_bytes = int(cache_cfg.max_gib * (1024**3)) // ranks_per_node
    if max_bytes <= 0:
        raise ConfigError(
            f"data.cache.max_gib={cache_cfg.max_gib} divided across {ranks_per_node} local ranks leaves 0 bytes.",
        )

    with ExitStack() as session:
        with _cache_progress(selected_splits) as on_progress:
            stats = session.enter_context(
                cached_dataset_files(
                    prepared.datasets,
                    splits=selected_splits,
                    mode=cache_cfg.mode,
                    max_bytes=max_bytes,
                    workers=cache_cfg.workers,
                    cache_dir=cache_cfg.dir,
                    on_progress=on_progress,
                ),
            )
        rank_note = f" ({ranks_per_node} local ranks)" if ranks_per_node > 1 else ""
        log.info("%s%s", stats.summary(), rank_note)
        yield stats if stats.files or stats.budget_reached else None
