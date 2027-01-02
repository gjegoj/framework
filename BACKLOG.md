# Backlog

Deferred ideas and future features tracked here to avoid adding code without an active consumer.

## 2026-12-05

### Contrastive Learning (DONE)
- **Why:** Support representation learning from unlabeled images.
- **What's needed:**
  - Generate independent augmented views of the same sample.
  - Support contrastive tasks without a target encoder.
  - Implement contrastive objectives (InfoNCE, NT-Xent).
  - Reuse pretrained encoders in downstream tasks.

### Mask Inputs in `data.inputs` (Multi-Input `image + mask` Models)
- **Why:** Enable models that consume an image together with a spatially aligned mask as model inputs (e.g., inpainting, interactive/ROI-guided classification or segmentation, 4-channel RGBM backbones).
- **What's needed:**
  - Lift the single-input restriction in `src/mlfw/pipeline/build.py` once multi-input models are supported.
  - Route `Geometry.MASK` encoders in `data.inputs` through `ImageTransformPipeline.resolve_targets(...)` and `AlbumentationsPipeline` so masks stay aligned with their images. Data preparation currently accepts these masks only in `data.aux`.

### On-Device Batch Normalization (`uint8` H2D -> GPU Normalize)
- **Why:** Reduce DataLoader shared-memory RAM and host-to-device PCIe bandwidth by 4x on discrete CUDA GPUs with large inputs (`512x512+`, video/3D, high `num_workers`), and optionally fold `uint8 -> float` normalization directly into exported ONNX/TorchScript models.
- **What's needed:**
  - Support keeping `uint8` tensors out of CPU sample transforms (`ToTensorV2` without `A.Normalize`) and applying device-side normalization (e.g., `albumentations.batch.InputNormalizer` or a model-bound normalization module) after accelerator transfer.
  - Enforce a single source of truth for normalization stats so normalization is never applied twice during training or skipped during inference/export.

### Per-Source / Conditional Sample Transforms (`SwitchTransform`)
- **Why:** Apply different augmentation branches to subsets of the same split (e.g., light augmentations on clean photos vs. strong augmentations on noisy/hard photos across multiple CSVs or by a domain/quality/class column) without duplicating shared `Resize` / `Normalize` / `ToTensorV2` steps and without wiring boilerplate `data.aux` encoders.
- **What's needed:**
  - Add `SwitchTransform(ImageTransformPipeline)` taking `column` (e.g., `_source` from `TableSource`, or any CSV column) + `branches` (+ optional `default`, with `null` branch = passthrough), reading the routing key from `sample.meta` (auto-collecting required `meta_columns` in `pipeline/build.py`) and forwarding `resolve_targets(...)` to every child branch.

### Per-Source Evaluation Metrics (`val` / `test` Breakdown by `_source`) (DONE for `test`; `val` deferred)
- **Why:** Track aggregate metrics alongside per-source metrics (e.g., `open_source` vs. `local` production data) so strong scores on one source cannot hide regressions on another.
- **Done (`test`):** Automatic single-pass per-source scalar metrics on `Stage.TEST` when a split has `> 1` `_source`, routed onto overall metric charts as `test/<source>`, summarized overall-only in `SummaryTracker`, hidden from `MetricsProgressBar`, and rendered in a `Test by source` Rich table (`mlfw train` and `mlfw test`).
- **Deferred:** Extending per-source breakdown to `Stage.VAL` if needed.

### Revisit Top-Level Package Layout After Core Capability Modules Settle (DONE)
- **Why:** Reduce top-level package sprawl once `models/`, `losses/`, `metrics/`, `tasks/`, `training/`, and `callbacks/` reach their real scope without introducing package dependency cycles.
- **Decision (2027-01-02):** Kept the current flat 14-package layout; `callbacks/` (~2.2k LOC) and `losses/` (~1.8k LOC) outgrew subpackage size and preserve distinct third-party quarantines (`mlviz`/`rich` vs. `torchmetrics`/`smp`) and 1-to-1 alignment with YAML sections.

## 2026-12-09

### DDP Safety for Gallery Metrics & Partial-Label Evaluation
- **Why:** Multi-GPU (`DDP`) evaluation has two subtle edge cases with gallery metrics and `ignore_index`:
  1. A view can receive updates on only some ranks when others see only ignored samples. Skipping metric computation locally can hang TorchMetrics synchronization.
  2. Standard `DistributedSampler` pads indivisible eval splits with duplicate sample indices; `EmbeddingMetric` currently drops only the diagonal self-match, so duplicated samples become trivial perfect neighbors.
- **What's needed:**
  - Coordinate metric collection skip decisions globally across ranks (or allow empty local gallery states to enter `dist_reduce_fx="cat"` cleanly) during the `training/` DDP pass.
  - Lift the temporary `world_size > 1` guard in `TrainingModule.on_test_start` once per-source test metrics synchronize empty local states in a single agreed `(source, task, view, alias)` order across ranks.
  - Define how to report metrics when every target in a split is ignored despite the view receiving updates.
  - Propagate sample indices into `EmbeddingMetric` under DDP and deduplicate padded indices after `all_gather` before computing retrieval/verification scores.

### Explicit Omitted `val/loss` for Open-Set Tasks & Validation-Fixed Verification Threshold
- **Why:** Open-set `MetricLearningTask` currently returns `0.0` loss on `val`/`test` because training prototypes do not cover held-out identities, which makes `val/loss` constant `0.0` for single-task open-set runs; additionally, `Verification` currently picks `best_balanced_accuracy` independently per split.
- **What's needed:**
  - Support optional `TaskResult.loss: Tensor | None` in `TrainingModule` during the `training/` refactor so omitted evaluation losses are not logged as `0.0`.
  - Optionally support transferring the validation-selected verification threshold to `test` evaluation.

## 2026-12-10

### Configurable Export Output Modes Across All Task Families (DONE)
- **Why:** Different deployment consumers need different graph outputs from the same trained model — this applies globally across tasks, not only to `BinnedRegressionTask`:
  - `classification` / `segmentation`: raw logits vs. probabilities (`softmax`/`sigmoid`) vs. `argmax` predictions.
  - `metric_learning`: L2-normalized embeddings vs. raw head outputs / class cosines.
  - `binned_regression`: expected scalar value (`predict()`), full bin probability distribution (`softmax`), raw bin logits, or uncertainty-aware `(mean, std)` (computed from `softmax(bin_logits)` and `bin_centers`).
- **Done:** Implemented `tasks.<name>.export` (`raw`, `softmax`, `sigmoid`, `expected`, `normalize`, plus `predict` for custom tasks) owned directly by `Task` (`export_modes`, `export_postprocess`, `export_metadata`), wired into `DeployableModel`'s registered `nn.ModuleDict` postprocessors across ONNX, PT2, TorchScript, and MNN backends with `CosineHead` defaulting to `raw`.

### Optional Histogram Padding for `HLGaussLoss` / `BinnedRegressionTask`
- **Why:** Without support padding beyond `[min_value, max_value]`, truncated Gaussian tails near the endpoints shift the HL-Gauss target expectation slightly inward (e.g., ~`0.37 * bin_width` right at `min_value`/`max_value`, as analyzed in Imani et al., *Investigating the Histogram Loss in Regression*, JMLR 2024). When training pure `hl_gauss` without `expectation` on edge-heavy datasets or coarse grids (`num_bins <= 15`), explicit padding bins can remove that boundary bias.
- **What's needed:**
  - Evaluate an explicit, opt-in padding mechanism (e.g., extra boundary bins on the task grid while keeping `ContinuousEncoder` bounds strictly on `value_range`) and settle its interaction with `view: bins` classification metrics (where padding bins never receive ground-truth labels and affect macro-averaged metrics).

## 2026-12-12

### Numeric Class Names and Label Indices (DONE)
- **Why** — Automatic index aliases let a tie (`0`) match the first class in `["-1", "1"]`.
- **Resolution** — Label and multilabel encoders accept only declared class names. Their order defines the output indices. For numeric labels, declare the actual values, e.g. `["0", "1"]`.

### Multi-Encoder Models
- **Why** — Support multiple encoders for inputs of the same or different modalities, such as several image streams or images and text (e.g., CLIP and SigLIP).
- **What's needed** — Use concrete tasks to decide how many encoders to use, which inputs each encoder processes, and how the task uses their outputs.

### Input Copying for Repeated Views
- **Why** — With `views > 1`, in-place transforms can change subsequent views. Copying the full image before each crop can reduce throughput.
- **What's needed** — Profile training throughput and worker memory with and without per-view copies at representative source resolutions and worker counts. Use the results and actual transform requirements to decide whether to isolate draws.

## 2026-12-13

### DataLoader `pin_memory` for `Batch` (DONE)
- **Why** — PyTorch skips the tensors inside our custom `Batch` when `data.loader.pin_memory` is enabled.
- **Done** — Implemented `Batch.pin_memory()` in `src/mlfw/core/entities.py` (tested in `tests/unit/core/test_entities.py`).

### Review Regression Tasks for Simplification (DONE)
- **Why** — [RegressionTask and BinnedRegressionTask](src/mlfw/tasks/regression.py) handle scalar and multi-output targets differently across losses and metrics. Some of that complexity may be avoidable.
- **What's needed** — Review shape handling, loss compatibility checks, and metric preparation. Identify simplifications that preserve prediction shapes, prevent unintended broadcasting, and keep both continuous and bin-level metrics correct.

## 2026-12-15

### Replacing Collections in Inherited Configs and CLI Overrides (DONE)
- **Why** — Overriding `{0: red, 1: green, 2: blue}` with `{0: cat, 1: dog}` retains `blue` and builds a three-output head. Switching between a list and a mapping fails during composition.
- **Done (2027-01-02)** — Added `_replace_: true` for explicit full-mapping replacement and automatic `dict ↔ list` container switching uniformly across YAML `extends`, CLI dotlist overrides, and HPO `overrides:` in `src/mlfw/config/loader.py`, with element-level list-index override protection and no domain key special-casing.

### Custom Loss Arguments
- **Why** — A task author must declare a new argument in the loss registry for static validation and supply its value in `Task.loss_kwargs()`. The registry declaration applies to every task, so a missing value may only surface during assembly.
- **What's needed** — Revisit this contract when another task needs custom arguments. Keep `mlfw validate` usable without loading data or constructing tasks.

### Dotted Targets in Isolated Catalogs (DONE)
- **Why** — With an empty catalog, validation requires arguments such as `torch.optim.SGD`'s `params` even though the pipeline supplies them.
- **What's needed** — During the configuration review, align CLI and Python validation with assembly. Preserve direct validation with built-ins and keep short names local to the supplied catalog.

### Reusing Run Directories (DONE)
- **Done (2027-01-01)** — New training runs, including warm starts, reject an existing `run.output_dir/config.yaml` before opening the run log. Only an explicit `run.resume` can reuse a saved run. Exclusive config creation also prevents simultaneous launches from overwriting one another's config.
- **Acceptance case** — Train with SGD at `lr=0.05`, then retry in the same directory with `lr=-0.1`. The failed retry must leave the original checkpoint and its configuration intact.

## 2026-12-16

### Unused Trainable Parameters under DDP
- **Why** — Default DDP can fail on the second step when trainable parameters do not contribute to the loss. DPT skips the final norm and classifier of `tu-vit_tiny_patch16_224`. Selecting DINOv3 stages `[1, 4, 7, 10]` leaves block 11 unused. An SMP model trained only through `embedding` leaves its decoder unused.
- **What's needed** — During the training review, test two consecutive steps for these cases. Include DINOv3 segmentation ending at block 11 and U-Net with both segmentation and classification as controls. Preserve checkpoint keys and the default strategy.
- **Workaround** — For intentionally unused branches, set `training.strategy` to `ddp_find_unused_parameters_true`.

### Validation Loss with Missing Labels
- **Why** — `TrainingModule` weights each batch loss by its row count. When cross-entropy excludes ignored labels, changing the batch size can change which checkpoint wins on `val/loss`.
- **What's needed** — During the training review, aggregate evaluation losses using the denominator of each reduction. Account for all-ignored batches, pixel masks and class weights. Preserve training gradients.
- **Acceptance case** — With targets `[0, 0, 0, -100]` and `ignore_index=-100`, use logits `[0, 0]` except for `[0, 4]` on the third row. Mean cross-entropy over valid labels must be `1.801481` at batch sizes 1, 2 and 4.

### Missing Validation Metrics
- When a task skips a validation pass or a metric omits a field, Lightning can retain the previous
  score in `callback_metrics`. In a two-epoch run, both checkpoints recorded `current_score=0.25`
  even though the second pass omitted `accuracy`.
- During the training review, address stale values in checkpoint monitors and `RunResult.metrics`
  while allowing tasks to skip updates.

### Retrieval with Identical Embeddings
- With four identical nonzero embeddings, reordering IDs from `[0, 0, 1, 2]` to `[1, 2, 0, 0]` changed mAP
  from `1` to `1/3`. Decide how to handle tied neighbors in recall and mAP. Keep verification at `0.5` for collapse.

### ClearML Reporting for Losses and Metrics (DONE)
- Report loss and metric series once. Use the original epoch results before reset for labeled confusion
  matrices and ROC and precision-recall curves. Keep scalar monitor keys independent of display names.

## 2026-12-18

### Module-Path Learning Rate Overrides (`decoder`, `projection`, Arbitrary Submodules)
- **Why:** `tasks.<name>.lr` applies to `model.heads[name]` and `tasks[name].parameters()`, leaving shared modules such as `SmpModel.decoder` or `Model.projection` in the `"shared"` parameter group. When fine-tuning a pretrained encoder with a randomly initialized decoder or projection and a parameterless head, users may need a separate learning rate for those shared submodules.
- **What's needed:** Design an explicit submodule LR override contract (validated against `model.named_modules()` without silently falling back on typos) once a concrete training workload requires it.

### Automatic `no_weight_decay` Parameter Splitting
- **Why:** Separating biases, 1D normalization weights, and positional embeddings into `weight_decay=0.0` groups is standard for ViT/ConvNeXt training, while keeping `LearningRateMonitor` charts clean instead of duplicating every LR curve for decayed vs. non-decayed groups.
- **What's needed:** Add opt-in decay exclusion rules aligned with `timm` conventions and verify interaction with per-task LR groups and `LearningRateMonitor` naming.

### Layer-Wise Learning Rate Decay (LLRD)
- **Why:** Fine-tuning deep Vision Transformers and ConvNeXt backbones benefits from decaying the learning rate exponentially by layer depth.
- **What's needed:** Design depth-based parameter grouping per encoder family with explicit decay factor configuration once a concrete fine-tuning experiment needs it.

## 2026-12-21

### Dataset Summary Callback (`DatasetSummary` + `data/statistics.py`) (DONE)
- **Why:** Inspecting class balance and target value distributions across splits before epoch 0 helps catch data bugs and class imbalance early.
- **Done:** Implemented `core/statistics.py`, single-pass `data/statistics.py` (`Label`, `Multilabel`, `Continuous`, opt-in `Mask`, `Identity`, per-source breakdown), standalone tabbed HTML report in `mlviz/summary.py`, and `dataset_summary` callback logging a unified `Dataset` table (plus warning lines for data issues) and uploading `dataset/summary` HTML to `HtmlTracker` destinations.

### Scheduled Loss Parameter Annealing (`Anneal`) (DONE)
- **Why:** Useful for ramping task weights, composite term weights, or scalar loss hyperparameters (e.g. focal `gamma`, ArcFace `margin`, `label_smoothing`) across epochs.
- **Done:** Implemented `Anneal` (`_target_: anneal`) with train-only application (eval/test hold base YAML values), `after`/`until` epoch bounds, pipeline-owned target wiring via `Task.set_weight` and `CompositeLoss.set_weight`, build-time validation and duplicate target detection, stateless checkpoint resume, and `schedule/<task>/<parameter>` logging.

### TensorRT Export Backend (DONE)
- **Done (2026-12-30):** `TensorRtExporter` compiles an intermediate ONNX model into a GPU-specific `.engine` and verifies FP32 and FP16 predictions at the minimum, preferred and maximum batch sizes on CUDA.

### Optional Dependency Groups (`[project.optional-dependencies]`) (DONE)
- **Why:** Keep the core installation lightweight and resilient across platforms/Docker images when `mlfw` is installed as a library, avoiding mandatory installs of native/heavy optional integrations (`onnx`, `onnxscript`, `onnxruntime`, `mnn`, `clearml`, and `tensorrt`).
- **What's needed:**
  - Move optional export and tracking packages into `[project.optional-dependencies]` (`onnx`, `mnn`, `clearml`, `export`) in `pyproject.toml`, using `uv sync --extra all` for local development and CI. Select `--extra tensorrt` separately on Linux GPU hosts.
  - Ensure lazy imports with clear `ConfigError` install hints in `OnnxExporter` (matching `MnnExporter` and `ClearMLTracker`) and guard optional-backend tests with `pytest.importorskip` when running without extras.

### ClearML Agent Remote Overrides & HPO Support
- **Why:** Enable ClearML `HyperParameterOptimizer` and UI-cloned remote runs on ClearML Agents to override experiment hyperparameters without changing the YAML schema.
- **What's needed:** When `not Task.running_locally()`, read remote overrides from ClearML (`connect_configuration(..., ignore_remote_overrides=False)` or `task.connect(...)`) before `ExperimentConfig.model_validate` and `validate_experiment`, keeping local runs strictly deterministic.

## 2026-12-22

### Self-Contained Run Configuration & Dataset-Free Checkpoint Export
- **Why:** Today `mlfw export` still reads the configured dataset (to obtain fitted target vocabularies and real input examples), and a saved `config.yaml` pointing to an external `classes.txt` can drift if that file is later edited on disk.
- **What's needed:** Snapshot resolved class vocabularies into the saved run configuration (or persist minimal inference metadata alongside checkpoints), verify class-vocabulary compatibility (name and index order) when loading checkpoints for warm-start (`run.checkpoint`), `run.resume`, and standalone evaluation (`mlfw test`), and support dataset-free export from an explicit input shape/dtype when training data is no longer present.

## 2026-12-24

### Log CLI Launch Command (DONE)
- **Why:** Recording the exact shell command used to start a run (and optionally working directory) makes experiments easier to reproduce and audit alongside `run.log` and remote tracker runs.
- **What's needed:** Log `shlex.join(sys.argv)` (and optional `cwd`) on rank 0 in `run_experiment` so it lands in `run.log` (and ClearML Console via captured streams), and optionally expose it in ClearML task metadata without polluting `ExperimentConfig` or saved `config.yaml`.

### Verify Optimizer Parameter-Group Layout on Resume
- **Why:** PyTorch restores `optimizer_states` positionally; if a user reorders `tasks:` or changes per-task `lr` groups in YAML before `run.resume`, learning rates and momentum buffers can silently swap between identically shaped heads.
- **What's needed:** Persist ordered parameter names per optimizer group in full Lightning checkpoints (`TrainingModule.on_save_checkpoint`) and reject mismatched layouts with a `ConfigError` during `on_load_checkpoint`.

## 2026-12-25

### Knowledge Distillation Extensions
- Check that `run.resume` uses the original teacher, including its weights and preprocessing.
- Support multiple teachers, separate input transforms, grouped inputs and multiple views when an experiment needs them.
- Define explicit alignment for different spatial grids, ViT tokens, class vocabularies and regression bins.
  Require a declared scale before applying KL to cosine scores.
- Consider feature-only runs with `tasks: {}`, scheduled term weights, optional validation against the teacher and
  merging a frozen teacher's PEFT adapter for inference.
- Support distilling intermediate activations inside task heads (`head_feature` / `tasks.<name>.head.features`)
  when an experiment needs head-internal alignment.

## 2026-12-29

### Shared-Memory RAM Cache Backend (`torch.share_memory_()`)
- **Why:** Keep v1 file cache single-backend (`mmap`, where Linux `dir: /dev/shm` already provides tmpfs RAM without
  segmented arenas, tail fragmentation, or `torch_shm_manager`). Add a `torch.share_memory_()` backend only if
  end-to-end benchmarks show `mmap` is a bottleneck or temp-file-free operation is required.
- **What's needed:** Profile full `warmup + epochs` throughput and peak memory on representative local and network
  datasets; if justified, add an internal RAM reader behind the existing `FileReader` boundary without changing
  encoders, `TableDataset`, or `pipeline`.

### Remove Deprecated `TorchScriptExporter` Stub (DONE)
- **Why:** PyTorch 2.16 removed `torch.jit.trace`, `torch.jit.save`, and `torch.jit.load`. The `torchscript` backend
  is kept as a deprecated migration stub that logs a warning and raises `ExportError` guiding users to `pt2` or `onnx`.
- **What's needed:** Delete `src/mlfw/export/backends/torchscript.py`, its exports/registration, and its stub test
  once existing configs finish migrating to `pt2` or `onnx`.

## 2027-01-02

### Hybrid Muon + AdamW Optimizer
- **Why:** PyTorch 2.16 ships `torch.optim.Muon` (Newton-Schulz orthogonalized updates for 2D weight matrices),
  which accelerates convergence on vision backbones, while `Muon` accepts only 2D tensors and fails on 1D norms,
  biases, embeddings, and 4D convolutions if wired directly via `_target_: torch.optim.Muon`.
- **What's needed:** Add a compact routing wrapper in `training/optimization.py` / `pipeline/optimization.py` sending
  hidden 2D (and reshaped 4D conv) weights to `Muon` and remaining parameters (biases, 1D norms, embeddings, heads)
  to `AdamW`, keeping checkpoint save/resume and per-task LR groups consistent.

### Greedy Model Soups and WiSE-FT Weight-Space Ensembling
- **Why:** Combining compatible checkpoints from an HPO sweep (`keep_checkpoints: all`) or multi-seed runs improves
  accuracy and OOD robustness with zero extra inference latency (same exported ONNX/TensorRT graph).
- **What's needed:** Add a post-training/HPO utility that greedily averages compatible checkpoints improving the
  validation metric (Greedy Model Soup) and supports linear interpolation between pretrained and fine-tuned weights
  (WiSE-FT).

### Post-Training Probability Calibration (Temperature Scaling & ECE)
- **Why:** Modern vision backbones (especially ViTs/ConvNeXt and runs with MixUp or ArcFace) produce overconfident
  probabilities.
- **What's needed:** Fit a scalar temperature `T` on validation logits (L-BFGS), report ECE/Brier calibration metrics,
  and optionally fold `logits / T` directly into `DeployableModel` export postprocessing (`softmax`/`sigmoid`) for
  calibrated ONNX/TensorRT/MNN outputs.

### Modern CV Losses (Asymmetric Loss, LogitNorm, Logit Adjustment, SubCenter ArcFace, SigLIP) (DONE)
- **Done (2027-01-02):** Added `AsymmetricLoss` (`asymmetric`), `LogitNormLoss` (`logit_norm`),
  `LogitAdjustmentLoss` (`logit_adjustment`), `sub_centers: int = 1` support in `ArcFaceLoss` (checkpoint-compatible
  at `sub_centers=1`), and `SigLIPLoss` (`siglip`) in `src/mlfw/losses/`, preserving `ignore_index`, MixUp soft
  targets, and mixed-precision safety. Added `LabelEncoder.count_classes()` and lazy `Stage.TRAIN`-only
  `class_priors` auto-injection in `src/mlfw/pipeline/tasks.py` (with explicit YAML override and `class_priors` in
  `loss_registry.injected_params`).
