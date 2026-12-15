"""Experiment fit/test orchestration."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightning
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor

from mlfw.config import ExperimentConfig, format_config_yaml
from mlfw.core import ComponentCatalog, ConfigError, RunResult, Stage
from mlfw.pipeline.build import _assemble_experiment, validate_experiment
from mlfw.pipeline.logging import configure_logging, global_rank, log_file_only, reset_logging

log = logging.getLogger(__name__)


def _extract_scalar_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in raw_metrics.items()
    }


def run_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> RunResult:
    """Run fit and optional test with a complete custom catalog or the process defaults."""
    catalog = validate_experiment(config, catalog=catalog)
    configure_logging(config.run.log_level, config.run.output_dir / "run.log")
    try:
        lightning.seed_everything(config.run.seed, workers=True)
        built = _assemble_experiment(config, catalog)
        try:
            trainer = lightning.Trainer(
                default_root_dir=config.run.output_dir,
                callbacks=built.callbacks,
                logger=False,
                **config.training.trainer_kwargs(),
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid Trainer option in training config: {exc}") from exc

        if global_rank() == 0:
            rendered_config = format_config_yaml(config)
            config.run.output_dir.mkdir(parents=True, exist_ok=True)
            (config.run.output_dir / "config.yaml").write_text(rendered_config, encoding="utf-8")
            log_file_only(__name__, f"Resolved config:\n{rendered_config.rstrip()}")

        trainer.fit(built.training_module, datamodule=built.data)
        metrics = _extract_scalar_metrics(trainer.callback_metrics)

        checkpoint = next((callback for callback in built.callbacks if isinstance(callback, ModelCheckpoint)), None)
        best_checkpoint = checkpoint.best_model_path if checkpoint is not None else ""
        test_size = built.data.dataset_info.split_sizes.get(Stage.TEST, 0)
        if test_size > 0:
            log.info(
                "Evaluating test split (%d samples, checkpoint=%s)",
                test_size,
                best_checkpoint or "current weights",
            )
            trainer.test(
                built.training_module,
                datamodule=built.data,
                ckpt_path="best" if best_checkpoint else None,
            )

        metrics.update(_extract_scalar_metrics(trainer.callback_metrics))
        if metrics:
            summary = "\n".join(f"  {name}: {value:.6f}" for name, value in sorted(metrics.items()))
            log.info("Final metrics:\n%s", summary)
        if best_checkpoint:
            log.info("Best checkpoint: %s", best_checkpoint)
        return RunResult(
            run_dir=config.run.output_dir,
            best_checkpoint=Path(best_checkpoint) if best_checkpoint else None,
            metrics=metrics,
        )
    finally:
        reset_logging()
