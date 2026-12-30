# mlfw

`mlfw` is a config-driven PyTorch and Lightning framework for computer-vision and multi-task model training, evaluation, and deployment export. It is built for ML engineers and data scientists who define experiments in YAML and extend tasks, models, losses, callbacks, or export backends in Python.

## Quick start

Before you begin, install Python 3.14 and [uv](https://docs.astral.sh/uv/).

1. Sync project dependencies for local development (all optional extras included):

   ```bash
   make install
   ```

   To install `mlfw` as a standalone package/CLI without cloning the repository (available extras: `onnx`, `mnn`, `clearml`, `peft`, `export`, `all`):

   ```bash
   # Core only (training, evaluation, and PT2 export)
   uv pip install "mlfw @ git+https://github.com/gjegoj/framework.git@v3"

   # Full installation with all optional integrations
   uv pip install "mlfw[all] @ git+https://github.com/gjegoj/framework.git@v3"
   ```

2. Generate synthetic mock data (or point `data.source.path` at your CSV):

   ```bash
   uv run python scripts/make_mock_data.py
   ```

3. Validate an experiment configuration without loading data or constructing a model:

   ```bash
   uv run mlfw validate configs/classification.yaml
   ```

4. Run training and optional evaluation, passing dotlist overrides when needed:

   ```bash
   uv run mlfw train configs/classification.yaml training.max_epochs=3
   ```

5. Optional: export a trained checkpoint to deployment formats (ONNX, PT2, or MNN):

   ```bash
   uv run mlfw export --checkpoint CHECKPOINT_PATH --config CONFIG_PATH 'export.onnx={_target_: onnx}'
   ```

   Replace `CHECKPOINT_PATH` with a `.ckpt` or weight file and `CONFIG_PATH` with the experiment YAML file (omit the `export.onnx=...` override if `export:` is already configured in YAML, and pass `--output-dir OUTPUT_DIR` to override the default `run.output_dir/export`).

6. Optional: discover registered components, inspect constructor signatures, or generate JSON Schema for IDE completion:

   ```bash
   uv run mlfw list
   uv run mlfw inspect losses focal
   uv run mlfw schema --output schema.json
   ```

## Knowledge distillation

After generating the mock data, train a teacher and use [configs/distillation.yaml](configs/distillation.yaml)
to teach a smaller student from both class logits and image features.

```bash
uv run mlfw train configs/classification.yaml run.name=teacher model.model_name=resnet50
uv run mlfw train configs/distillation.yaml
```

Each named entry in `distillation.terms` adds its weighted loss to `train/loss`. Choose a student tensor from
the table below. Omit the term's `teacher` field to select the same tensor on the teacher.

| Selector | Where the name comes from |
| --- | --- |
| `{ task: label }` | A key in `tasks`. Uses the raw head output, before prediction or export transforms. |
| `{ feature: pooled }` | A model feature such as `pooled`, `embedding`, or an alias in `model.features`. |

For a pretrained encoder, replace the teacher's file paths with `model: { _target_: timm, model_name: resnet50, pretrained: true }`
and keep only feature targets on the teacher side. Both models receive the same transformed images, including batch
mixing. Check image size and normalization for both encoders.

Use `weight: 0` on a task to keep its metrics while training from the teacher. For an unlabeled output, also set
`target_encoder.column: null` and omit the task's loss, metrics and learning rate. If all task weights are zero,
monitor a specific metric or save the last checkpoint without a monitor. Only task losses contribute to `val/loss`
and `test/loss`, and both keys are absent when all task weights are zero.

The teacher runs once per training batch. Keep it available for `run.resume`. Term projections are restored from
the full checkpoint. Standalone `mlfw test` and `mlfw export` use the student alone.

## Repository layout

The repository separates framework source code, example YAML configurations, tests, helper scripts, and working docs:

| Path | Purpose |
| --- | --- |
| `src/mlfw/` | Framework source packages and the `mlfw` CLI |
| `configs/` | Example experiment YAML configurations for classification and multi-task runs |
| `tests/unit/` | Fast, isolated unit tests per package |
| `tests/e2e/` | End-to-end training, checkpoint resume, and export integration tests |
| `tests/test_layering.py` | Automated architectural gate enforcing package dependencies and third-party quarantine |
| `scripts/` | Dataset preparation utilities (for example, synthetic mock data and Oxford-IIIT Pet setup) |
| `docs/` | Code reviews and design notes |
| `AGENTS.md` | Engineering principles, ownership rules, and verification requirements |
| `BACKLOG.md` | Deferred features and completed roadmap milestones |
| `Makefile` | Shared commands for installation, testing, typechecking, and pre-commit hooks |

## Package architecture

Dependencies inside `src/mlfw/` point inward toward `core/`, which has no third-party runtime imports. The automated tests in [tests/test_layering.py](tests/test_layering.py) enforce package boundaries and quarantine third-party libraries to their owning adapters:

| Package | Responsibility |
| --- | --- |
| `core/` | Domain types (`Batch`, `Sample`, `ModelOutput`, `TargetInfo`, `TensorInfo`), protocols (`ExperimentTracker`, `ArtifactTracker`, `CheckpointWeights`), `ComponentCatalog`, and framework errors |
| `config/` | YAML loading with `extends` inheritance and OmegaConf interpolation, Pydantic schema (`ExperimentConfig`), recursive `_target_` instantiation, and signature introspection; independent of ML libraries |
| `data/` | Tabular data sources, split strategies (`random`, `stratified`, `group`, `column`), input and target encoders (`image`, `label`, `mask`, `continuous`, `multilabel`, `identity`, `text`, `raw`), `TableDataset`, collation, and samplers |
| `transforms/` | Sample-level image pipelines (`albumentations` with multi-view and multi-input routing, plus normalization extraction) and GPU batch transforms (`MixUp`, `CutMix`) |
| `models/` | `Model` and `ImageModel` base classes, `timm` and `segmentation-models-pytorch` adapters, prediction heads (`linear`, `mlp`, `cosine`, `conv`), projections, feature hooks, and strict weight loading (`load_weights`) |
| `losses/` | Supervised, segmentation, binned regression (`HLGaussLoss`, `ExpectationLoss`), metric learning (`ArcFaceLoss`), contrastive (`InfoNCELoss`, `TripletMarginLoss`), ranking, and weighted `CompositeLoss` objectives |
| `metrics/` | TorchMetrics registry, gallery retrieval metrics (`RecallAtK`, `MeanAveragePrecision`, `Verification`), and curve or matrix preparation |
| `tasks/` | Task contracts (`classification`, `binary_classification`, `multilabel`, `segmentation`, `binary_segmentation`, `regression`, `binned_regression`, `metric_learning`, `contrastive`, `ranking`) defining head outputs, loss wiring, `predict()`, and metric views |
| `training/` | `TrainingModule` (Lightning orchestration), `TrainingData` (`LightningDataModule`), `TrackerLogger`, and optimizer or scheduler factories (`warmup_cosine`, per-task learning-rate groups) |
| `callbacks/` | Lightning callbacks (`Freeze`, `EMA`, `Anneal`, `TreeModelSummary`, `MetricsProgressBar`) |
| `tracking/` | Experiment tracker adapters (`ClearMLTracker` for scalars, curves, confusion matrices, config, and artifact uploads) |
| `export/` | `DeployableModel` positional tensor wrapper, `Exporter` contract, multi-batch numerical parity verification (`verify_artifact`), `model.json` manifest, and `backends/` (`onnx`, `pt2`, `mnn`) |
| `pipeline/` | Composition root (`validate_experiment`, `validate_export`, `run_experiment`, `export_checkpoint`) that wires components, checks cross-component constraints, and configures logging |
| `cli.py` | Typer CLI entry point exposing `validate`, `train`, `export`, `list`, `inspect`, and `schema` |

## Development

To verify lint, formatting, strict mypy typechecking, and the full pytest suite, run the following commands:

```bash
.venv/bin/ruff check
.venv/bin/ruff format --check
make check
```

To run all pre-commit hooks across tracked files, run `make pre-commit`. For design principles and working agreements, see [AGENTS.md](AGENTS.md). For planned and deferred work, see [BACKLOG.md](BACKLOG.md).
