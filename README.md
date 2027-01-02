# mlfw

**Train, evaluate, and export computer vision models from one YAML file.**

mlfw is a PyTorch and Lightning framework for data scientists and ML engineers.
Train a single classifier or share an encoder across tasks. Add custom components in Python.

[Quick start](#quick-start) · [Task examples](#task-examples) · [Recipes](#recipes) · [Install the CLI](#install-the-cli) · [Development](#development)

```mermaid
flowchart LR
    accTitle: From experiment config to test metrics
    accDescr: The classification example trains and validates a model, tests its best checkpoint, and optionally exports it.
    config("Experiment<br/>YAML") --> data("Data")
    config --> model("Model")
    config --> tasks("Tasks")
    data & model & tasks --> fit("Train and<br/>validate")
    fit --> best("Best<br/>checkpoint")
    best --> test("Test metrics")
    best -.-> export("Verified export")

    classDef source fill:#164E63,stroke:#164E63,color:#FFFFFF
    classDef part fill:#E8F4F7,stroke:#78ACBA,color:#143C4B
    classDef result fill:#EDF0FF,stroke:#919BDA,color:#303974
    class config,best source
    class data,model,tasks,fit part
    class test,export result
```

## Quick start

Use Python 3.14, [uv](https://docs.astral.sh/uv/), and Git. The [classification example](configs/classification.yaml)
trains ResNet-18, tests the best checkpoint, and supports optional export.

1. Clone the repository to get the configs and data generator:

   ```bash
   git clone --branch v3 https://github.com/gjegoj/framework.git
   cd framework
   ```

2. Generate 60 images in `data/mock/` and validate the config:

   ```bash
   uv run python scripts/make_mock_data.py
   uv run mlfw validate configs/classification.yaml
   ```

3. Train for one epoch to distinguish red, green, and blue:

   ```bash
   RUN_DIR="runs/demo-$(date +%Y%m%d-%H%M%S)"
   uv run mlfw train configs/classification.yaml \
     vars.epochs=1 run.output_dir="$RUN_DIR"
   ```

Look for accuracy and F1 in the **Test** column. The run saves the resolved config in `$RUN_DIR/config.yaml`
and the checkpoint with the lowest validation loss in `$RUN_DIR/checkpoints/best.ckpt`.

Each new training run needs its own output directory. By default, `run.name` selects `runs/<project>/<name>`.
If `run.output_dir` already contains `config.yaml`, choose a fresh directory, even when starting from weights
with `run.checkpoint`. To continue an existing run, set `run.resume` to a full Lightning checkpoint.

<details>
<summary><strong>Test the checkpoint again or export it to PT2</strong></summary>

Keep the resolved config and the checkpoint from the same run together. The saved config includes your overrides.
The run log shows the actual best checkpoint path.

```bash
uv run mlfw test --config "$RUN_DIR/config.yaml" \
  --checkpoint "$RUN_DIR/checkpoints/best.ckpt"

uv run mlfw export --config "$RUN_DIR/config.yaml" \
  --checkpoint "$RUN_DIR/checkpoints/best.ckpt" 'export.pt2={_target_: pt2}'
```

Check `$RUN_DIR/export/` for `model.pt2` and `model.json`. mlfw compares the exported model with PyTorch
at multiple batch sizes. Use `--output-dir` to change the destination. Omit the override if the config defines `export`.
For other formats, install the matching extra and use `onnx`, `mnn`, or `tensorrt` (TensorRT targets Linux with CUDA 13
and an NVIDIA GPU; load engines only from trusted sources).

</details>

## Task examples

Pick a starter and set the CSV path, image directory, and target columns for your data.
See [example configurations](configs/README.md) for the expected columns, losses, and metrics.

| Goal | Starter configs |
| --- | --- |
| Classify images | [Binary](configs/tasks/binary_classification.yaml) · [Multiclass](configs/classification.yaml) · [Multilabel](configs/tasks/multilabel.yaml) |
| Predict masks or values | [Segmentation](configs/tasks/segmentation.yaml) · [Regression](configs/tasks/regression.yaml) · [Binned regression](configs/tasks/binned_regression.yaml) |
| Learn embeddings | [Metric learning](configs/tasks/metric_learning.yaml) · [Contrastive learning](configs/tasks/contrastive.yaml) |
| Share an encoder | [Multi-task learning](configs/tasks/multitask.yaml) |

<details>
<summary><strong>How one encoder serves four tasks</strong></summary>

In [multitask.yaml](configs/tasks/multitask.yaml), three heads predict a binary label, a category, and age
from pooled features. A U-Net decoder supplies spatial features for the segmentation mask.

```mermaid
flowchart LR
    accTitle: One encoder, four tasks
    accDescr: Three tasks share pooled features. The mask uses the U-Net decoder. The four task losses contribute to one weighted sum.
    encoder("ResNet-18<br/>encoder") --> pooled("Global pooling")
    encoder --> decoder("U-Net decoder")
    pooled --> binary("Binary label")
    pooled --> category("Category")
    pooled --> age("Age")
    decoder --> mask("Mask")
    binary & category & age & mask --> total("Weighted<br/>loss")

    classDef shared fill:#164E63,stroke:#164E63,color:#FFFFFF
    classDef feature fill:#E8F4F7,stroke:#78ACBA,color:#143C4B
    classDef task fill:#EDF0FF,stroke:#919BDA,color:#303974
    class encoder,total shared
    class pooled,decoder feature
    class binary,category,age,mask task
```

Each task has its own metrics. The training loss sums the four losses with a weight of `0.25`
for age (`tasks.age.weight`) and `1.0` for each other task.

</details>

## Recipes

To change the learning rate and training duration, save this override as `configs/demo.yaml`:

```yaml
extends: classification.yaml
vars:
  epochs: 5
  lr: 0.001
```

Run `uv run mlfw validate configs/demo.yaml` and check the resolved settings. Use `_target_` to select
a component by name (`AdamW`) or Python path (`torch.optim.SGD`). Changing `_target_` drops the old component's arguments.
Use `_replace_: true` inside a mapping to replace an inherited mapping instead of merging it; switching between a list and a mapping replaces automatically.

These recipes inherit [classification.yaml](configs/classification.yaml). To use one with a different task,
copy the settings you need. Adding the whole recipe to an `extends` list can replace your model and data source.

| Recipe | What to try |
| --- | --- |
| [GPU training](configs/recipes/gpu_fast.yaml) | Benchmark mixed precision, `channels_last`, compilation, fused AdamW, and the decoded image cache. |
| [Training schedule](configs/recipes/training_tricks.yaml) | Combine MixUp, warmup, cosine decay, encoder freezing, and exponential moving average weights. |
| [LoRA](configs/recipes/lora.yaml) · [Distillation](configs/recipes/distillation.yaml) | Attach a LoRA adapter to ResNet-18. Distillation supervises a student with a frozen teacher. |
| [ClearML](configs/recipes/clearml.yaml) | Track metrics, inspect the dataset summary, and plot ROC and precision-recall curves. |
| [Export](configs/recipes/export.yaml) | Export and verify ONNX, PT2, MNN, and optional TensorRT models after training. |

<details>
<summary><strong>GPU settings to benchmark</strong></summary>

Keep the model and batch size fixed. Measure one change at a time after warmup.

- Try `bf16-mixed` on supported GPUs. With fused AdamW, leave `gradient_clip_val` unset.
- Benchmark `channels_last` on your model. It can speed up ResNet or EfficientNet and slow down ConvNeXt.
- Set `training.train_metrics=false` to keep training loss, validation, and test metrics while skipping training metrics.
- For `training.compile=true`, measure compilation time separately.
- The memory-mapped cache uses up to 8 GiB in this recipe. On Linux, set `data.cache.dir=/dev/shm` to use tmpfs.

</details>

<details>
<summary><strong>Run hyperparameter search with Optuna</strong></summary>

Requires `mlfw[hpo]`. Validate the [classification sweep](configs/hpo/classification.yaml), then run trials:

```bash
uv run mlfw hpo configs/hpo/classification.yaml --validate-only
uv run mlfw hpo configs/hpo/classification.yaml
```

Re-running the same study resumes from `study.db` and updates `trials.csv` and `best_config.yaml`.
To track trials and a live optimizer summary in ClearML, pass `base_config=../recipes/clearml.yaml`.

</details>

## Install the CLI

If you have your own configs, install the core package for training, evaluation, and PT2 export.
Run these commands in a new project directory on macOS or Linux:

```bash
uv venv --python 3.14
uv pip install --torch-backend=auto \
  "mlfw @ git+https://github.com/gjegoj/framework.git@v3"
.venv/bin/mlfw --help
```

For optional integrations, replace `mlfw` in the package specifier with `mlfw[onnx]`, `mlfw[mnn]`,
`mlfw[export]`, `mlfw[peft]`, `mlfw[clearml]`, `mlfw[hpo]`, or `mlfw[all]`.
For TensorRT on Linux hosts with CUDA 13 and an NVIDIA GPU, add the separate `tensorrt` extra (for example, `mlfw[all,tensorrt]`).

## Development

Run `make install` (`uv sync --extra all`) in the repository to install the general-purpose extras.
On Linux GPU hosts, run `uv sync --extra all --extra tensorrt` to include TensorRT. Explore components or generate a JSON Schema:

```bash
uv run mlfw list
uv run mlfw inspect losses focal
uv run mlfw schema --output schema.json
```

<details>
<summary><strong>Where to extend the framework</strong></summary>

The [pipeline](src/mlfw/pipeline/) assembles the experiment. The [layering tests](tests/test_layering.py)
keep dependencies pointing toward [core](src/mlfw/core/).

- [Data](src/mlfw/data/) handles tabular sources, splits, and caching. [Transforms](src/mlfw/transforms/) include multi-view Albumentations pipelines, MixUp, CutMix, and Mosaic.
- [Models](src/mlfw/models/) connect `timm` and `segmentation-models-pytorch` backbones to [tasks](src/mlfw/tasks/).
- [TrainingModule](src/mlfw/training/module.py) computes losses, metrics, and training-only distillation terms. [Callbacks](src/mlfw/callbacks/) include EMA, Freeze, and Anneal.
- [mlviz](src/mlviz/) renders HTML reports. [Exporters](src/mlfw/export/) verify predictions against PyTorch. [HPO](src/mlfw/hpo/) runs Optuna sweeps with optional ClearML summaries.

</details>

Run these checks before submitting changes:

```bash
.venv/bin/ruff check
.venv/bin/ruff format --check
make check
```

See the [contribution guidelines](AGENTS.md), [config tests](tests/unit/config/test_shipped_configs.py), and [backlog](BACKLOG.md).
Run `make pre-commit` to check tracked files and apply automatic fixes.
