"""Experiment fit/test orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor

from mlfw.config import ExperimentConfig
from mlfw.core import CATALOG, ComponentCatalog, ConfigError, RunResult, Stage
from mlfw.pipeline.build import build_experiment
from mlfw.pipeline.logging import configure_logging, reset_logging


def _extract_scalar_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in raw_metrics.items()
    }


def run_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog = CATALOG) -> RunResult:
    """Run fit and optional test, returning scalar metrics and checkpoint information."""
    lightning.seed_everything(config.run.seed, workers=True)
    configure_logging(config.run.log_level.value, config.run.output_dir / "run.log")
    try:
        built = build_experiment(config, catalog=catalog)
        try:
            trainer = lightning.Trainer(
                default_root_dir=config.run.output_dir,
                callbacks=built.callbacks,
                logger=False,
                **config.training.trainer_kwargs(),
            )
        except TypeError as exc:
            raise ConfigError(f"Invalid Trainer option in training config: {exc}") from exc
        trainer.fit(built.training_module, datamodule=built.data)
        metrics = _extract_scalar_metrics(trainer.callback_metrics)

        checkpoint = next((callback for callback in built.callbacks if isinstance(callback, ModelCheckpoint)), None)
        best_checkpoint = checkpoint.best_model_path if checkpoint is not None else ""
        if built.data.dataset_info.split_sizes.get(Stage.TEST, 0) > 0:
            trainer.test(
                built.training_module,
                datamodule=built.data,
                ckpt_path="best" if best_checkpoint else None,
            )

        metrics.update(_extract_scalar_metrics(trainer.callback_metrics))
        return RunResult(
            run_dir=config.run.output_dir,
            best_checkpoint=Path(best_checkpoint) if best_checkpoint else None,
            metrics=metrics,
        )
    finally:
        reset_logging()
