# Example configurations

Every YAML file under `configs/` is validated automatically by [test_shipped_configs.py](../tests/unit/config/test_shipped_configs.py). Copy a task starter into your project, update `data.source.path` and target columns, and validate it before training:

```bash
mlfw validate PATH_TO_CONFIG.yaml
```

Replace `PATH_TO_CONFIG.yaml` with the path to your YAML file.

## Root example

This runnable baseline lives directly under `configs/`:

| Config | Purpose | Dataset expected |
| --- | --- | --- |
| [classification.yaml](classification.yaml) | Multiclass classification baseline | `scripts/make_mock_data.py` (`data/mock/data.csv`) |

## Task starters

Each file in `configs/tasks/` is self-contained (no `extends`), so you can copy a single file into your project:

| Config | Task family | Model | Expected CSV columns | Key losses / metrics |
| --- | --- | --- | --- | --- |
| [tasks/binary_classification.yaml](tasks/binary_classification.yaml) | `binary_classification` | `timm` (`resnet18`) | `image_path`, `label` (`negative`/`positive`) | BCE, Accuracy, F1, AUROC |
| [tasks/multilabel.yaml](tasks/multilabel.yaml) | `multilabel` | `timm` (`resnet18`) | `image_path`, `tags` (or 0/1 indicator columns) | BCE, Accuracy, macro F1, macro AP |
| [tasks/segmentation.yaml](tasks/segmentation.yaml) | `segmentation` | `smp` (`Unet` + `resnet18`) | `image_path`, `mask_path` (`255` ignored) | `cross_entropy` + `dice`, macro IoU |
| [tasks/regression.yaml](tasks/regression.yaml) | `regression` | `timm` (`resnet18`) | `image_path`, `score` | `HuberLoss`, MAE, R2 |
| [tasks/binned_regression.yaml](tasks/binned_regression.yaml) | `binned_regression` | `timm` (`resnet18`) | `image_path`, `age` | `hl_gauss` + `expectation`, MAE, bin accuracy |
| [tasks/metric_learning.yaml](tasks/metric_learning.yaml) | `metric_learning` | `timm` (`resnet18`) | `image_path`, `identity` | `arcface`, `recall_at_k`, `map`, `verification` |
| [tasks/contrastive.yaml](tasks/contrastive.yaml) | `contrastive` | `timm` (`resnet18`, `views: 2`) | `image_path` | `info_nce` with learnable temperature |
| [tasks/multitask.yaml](tasks/multitask.yaml) | `binary_classification`, `classification`, `segmentation`, `binned_regression` | `smp` (`Unet` + `resnet18`) | `image_path`, `binary`, `category`, `mask_path`, `age` | Multi-task loss weights, BCE, CE, `cross_entropy` + `dice`, `hl_gauss` + `expectation` |

## Feature recipes

Each file in `configs/recipes/` extends [classification.yaml](classification.yaml) and shows only the options needed to enable one feature:

| Config | What it adds | Notes |
| --- | --- | --- |
| [recipes/gpu_fast.yaml](recipes/gpu_fast.yaml) | `bf16-mixed`, `channels_last`, `train_metrics: false`, `compile: true`, `fused` AdamW, decoded `data.cache` | Leave `channels_last: false` for ConvNeXt; do not combine `fused: true` with `gradient_clip_val` under `bf16-mixed` |
| [recipes/training_tricks.yaml](recipes/training_tricks.yaml) | `MixUp` with cutoff, `warmup_cosine`, `freeze`, `ema` | Tune `until` / `after` by epoch count or fraction of `max_epochs` |
| [recipes/lora.yaml](recipes/lora.yaml) | In-place LoRA adapter (`r: 8, alpha: 16`) | Requires `mlfw[peft]`; adjust `target_modules` for your backbone |
| [recipes/distillation.yaml](recipes/distillation.yaml) | Teacher-to-student `logit_kl` and `cosine_distance` terms | Train a teacher first or pass a pretrained `teacher.model` for feature distillation |
| [recipes/clearml.yaml](recipes/clearml.yaml) | `ClearMLTracker`, auto-tags, `dataset_summary`, confusion matrix, ROC, PR | Requires `mlfw[clearml]` |
| [recipes/export.yaml](recipes/export.yaml) | Post-fit `onnx`, `pt2`, `mnn`, and optional `tensorrt` export with verification | Requires `mlfw[onnx]` / `mlfw[mnn]`; `tensorrt` requires Linux NVIDIA GPU + `mlfw[tensorrt]` |

## HPO

Optuna-based hyperparameter sweep configs live under `configs/hpo/` (requires `mlfw[hpo]`):

| Config | Base config | Objective | Notes |
| --- | --- | --- | --- |
| [hpo/classification.yaml](hpo/classification.yaml) | [classification.yaml](classification.yaml) | `val/label/f1` (`maximize`) | 20 trials, `TPESampler(seed=42)`, `MedianPruner`, tunes `lr`, `batch_size`, and `AdamW`/`SGD` |

Validate all search branches before running trials, then start the sweep:

```bash
mlfw hpo configs/hpo/classification.yaml --validate-only
mlfw hpo configs/hpo/classification.yaml
```

Re-running the same study resumes from `study.db` and updates `trials.csv` and `best_config.yaml`.
Pass `base_config=../recipes/clearml.yaml` to log per-trial runs and a live summary task in ClearML.
Both `sampler` and `pruner` support nested `_target_` entries (for example, `PatientPruner` wrapping `MedianPruner`).

## Customize a starter

Each recipe in `configs/recipes/` already inherits `classification.yaml`. To reuse settings from a recipe with another task starter, extend that task starter and copy only the fields you need:

```yaml
extends: tasks/segmentation.yaml

training:
  precision: bf16-mixed
  channels_last: true
  train_metrics: false
```
