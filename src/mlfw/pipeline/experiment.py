"""Experiment fit/test orchestration."""

from pathlib import Path
from typing import Any, cast

import lightning
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor

from mlfw.config import ExperimentConfig
from mlfw.core import CATALOG, ComponentCatalog, RunResult, Stage
from mlfw.pipeline.build import build_experiment
from mlfw.pipeline.logging import configure_logging


def run_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog = CATALOG) -> RunResult:
    """Run fit and optional test, returning scalar metrics and checkpoint information."""
    lightning.seed_everything(config.run.seed)
    configure_logging(config.run.log_level.value, config.run.output_dir / "run.log")
    built = build_experiment(config, catalog=catalog)
    training = config.training
    trainer = lightning.Trainer(
        default_root_dir=config.run.output_dir,
        max_epochs=training.max_epochs,
        precision=cast(Any, training.precision),
        accelerator=training.accelerator,
        devices=training.devices,
        gradient_clip_val=training.grad_clip,
        accumulate_grad_batches=training.accumulate_grad_batches,
        callbacks=built.callbacks,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(built.training_module, datamodule=built.data)
    metrics = {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in trainer.callback_metrics.items()
    }

    checkpoint = next((callback for callback in built.callbacks if isinstance(callback, ModelCheckpoint)), None)
    best_checkpoint = checkpoint.best_model_path if checkpoint is not None else ""
    if built.data.dataset_info.split_sizes.get(Stage.TEST, 0) > 0:
        trainer.test(
            built.training_module,
            datamodule=built.data,
            ckpt_path="best" if best_checkpoint else None,
        )

    metrics.update(
        {
            name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
            for name, value in trainer.callback_metrics.items()
        },
    )
    return RunResult(
        run_dir=config.run.output_dir,
        best_checkpoint=Path(best_checkpoint) if best_checkpoint else None,
        metrics=metrics,
    )
