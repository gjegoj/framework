"""Online distillation through real Lightning training, checkpoint restore, and standalone deployment."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import timm
import torch
from torch import Tensor, nn
from typer.testing import CliRunner

from mlfw.cli import app
from mlfw.config import (
    BatchTransformConfig,
    ComponentConfig,
    ExperimentConfig,
    SchedulerConfig,
    load_config,
    load_raw_config,
)
from mlfw.core import Batch, Layout, TensorInfo
from mlfw.export import TorchScriptExporter
from mlfw.models import ImageModel, load_weights
from mlfw.pipeline import evaluate_checkpoint, export_checkpoint, run_experiment
from mlfw.pipeline.build import build_experiment, build_export
from mlfw.transforms import CutMix, MixUp

pytestmark = pytest.mark.e2e


class TinyImageModel(ImageModel):
    """Keep the LoRA and resume runs small enough for exact CPU comparisons."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, width, 1), nn.BatchNorm2d(width), nn.SiLU())
        self.width = width

    @property
    def feature_info(self) -> Mapping[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, self.width)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.encoder(images).mean(dim=(2, 3))}


def _student_with_lora_teacher(path: Path) -> ExperimentConfig:
    raw = load_raw_config(path)
    raw["model"] = {"_target_": f"{__name__}.TinyImageModel", "width": 6}
    raw["tasks"]["shade"]["head"] = {"_target_": "mlp", "hidden_features": 6, "features": {"hidden": "fc1"}}
    teacher = ExperimentConfig.model_validate(raw)
    teacher.run.output_dir = path.parent / "teacher"
    teacher.run.test = False
    teacher.model.adapter = ComponentConfig(target="lora", target_modules=["0"], r=2, alpha=4)
    teacher.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", dirpath=str(teacher.run.output_dir))
    trained = run_experiment(teacher)
    assert trained.best_checkpoint is not None
    raw["model"]["width"] = 4
    raw["tasks"]["shade"]["head"]["hidden_features"] = 4
    raw["tasks"]["shade"]["lr"] = 0.02
    raw["callbacks"]["ema"] = {"_target_": "ema", "decay": 0.5}
    raw["distillation"] = {
        "teacher": {"config": trained.run_dir / "config.yaml", "checkpoint": trained.best_checkpoint},
        "terms": {
            "logits": {"student": {"task": "shade"}, "loss": {"_target_": "logit_kl", "temperature": 2}, "weight": 0.5},
            "pooled": {
                "student": {"feature": "pooled"},
                "loss": {"_target_": "mse"},
                "projection": {"_target_": "linear"},
            },
            "embedding": {
                "student": {"feature": "embedding"},
                "loss": {"_target_": "l1"},
                "projection": {"_target_": "linear"},
                "weight": 0.2,
            },
        },
    }
    return ExperimentConfig.model_validate(raw)


def test_lora_teacher_and_standalone_student_with_zero_gt_weight(
    classification_config: Callable[[], Path], tmp_path: Path
) -> None:
    config = _student_with_lora_teacher(classification_config())
    config.tasks["shade"].weight = 0.0
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", dirpath=str(tmp_path / "best"), monitor="val/shade/accuracy", mode="max"
    )
    assert config.distillation is not None
    teacher = config.distillation.teacher
    assert teacher.config is not None and teacher.checkpoint is not None
    reference = build_export(load_config(teacher.config)).model.eval()
    load_weights(reference, teacher.checkpoint)
    assert any("lora_B" in key and tensor.count_nonzero() for key, tensor in reference.state_dict().items())
    built = build_experiment(config)
    kd = built.training_module.distillation
    assert kd is not None
    batch = next(iter(built.data.train_dataloader()))
    output = built.model(batch.inputs)
    logits = output.outputs["shade"]
    with torch.no_grad():
        target = reference(batch.inputs).outputs["shade"]
    expected = (
        torch.nn.functional.kl_div((logits / 2).log_softmax(dim=1), (target / 2).softmax(dim=1), reduction="batchmean")
        * 4
    )
    torch.testing.assert_close(kd(output, batch.inputs).logs["logits"], expected)

    result = run_experiment(config)
    assert result.best_checkpoint is not None
    metrics = result.metrics
    assert "val/loss" not in metrics and "test/loss" not in metrics
    assert metrics["train/loss"] == pytest.approx(
        0.5 * metrics["train/distillation/logits"]
        + metrics["train/distillation/pooled"]
        + 0.2 * metrics["train/distillation/embedding"]
    )
    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)
    for state in (checkpoint["state_dict"], checkpoint["current_model_state"]):
        assert not any("teacher" in k or "lora_" in k for k in state)
        assert state["distillation.terms.embedding.projection.fc.weight"].shape == (6, 4)

    # Standalone commands run from the student's saved YAML after the teacher run is taken offline.
    teacher.config.parent.rename(tmp_path / "archived")
    saved = result.run_dir / "config.yaml"
    restored = load_config(saved)
    tested = evaluate_checkpoint(restored, checkpoint=result.best_checkpoint).metrics
    assert tested["test/shade/loss"] == pytest.approx(metrics["test/shade/loss"])
    assert "test/loss" not in tested
    args = ["--config", str(saved), "--checkpoint", str(result.best_checkpoint)]
    runner = CliRunner()
    evaluation = runner.invoke(app, ["test", *args])
    assert evaluation.exit_code == 0, evaluation.output
    exported = runner.invoke(app, ["export", *args, "export.script={_target_: torchscript}"])
    assert exported.exit_code == 0, exported.output
    model = build_export(restored).model.eval()
    load_weights(model, result.best_checkpoint)
    (predictions,) = TorchScriptExporter().load(result.run_dir / "export/model.pt")((batch.inputs["image"],))
    torch.testing.assert_close(predictions, model(batch.inputs).outputs["shade"].softmax(dim=1))


@pytest.mark.parametrize("transform", [MixUp, CutMix])
def test_multitask_distillation_uses_the_same_mixed_batch_once(
    classification_config: Callable[[], Path], monkeypatch: pytest.MonkeyPatch, transform: type[MixUp | CutMix]
) -> None:
    config = _student_with_lora_teacher(classification_config())
    config.tasks["auxiliary"] = config.tasks["shade"].model_copy(deep=True, update={"weight": 0.25})
    config.transforms.batch = BatchTransformConfig(target=transform.__name__)
    mixed: list[Tensor] = []
    student: list[Tensor] = []
    teacher: list[Tensor] = []
    mix = transform.__call__
    encode = TinyImageModel.encode_images

    def record_mix(self: MixUp | CutMix, batch: Batch) -> Batch:
        result = mix(self, batch)
        mixed.append(result.inputs["image"].clone())
        return result

    def record_images(self: TinyImageModel, images: Tensor) -> dict[str, Tensor]:
        if self.training:
            student.append(images.clone())
        elif self.width == 6 and len(images) > 1:  # Skip the single-image feature probe.
            assert not torch.is_grad_enabled()
            teacher.append(images.clone())
        return encode(self, images)

    monkeypatch.setattr(transform, "__call__", record_mix)
    monkeypatch.setattr(TinyImageModel, "encode_images", record_images)
    metrics = run_experiment(config).metrics
    assert len(student) == len(teacher) == len(mixed) == 3
    torch.testing.assert_close(student, mixed)
    torch.testing.assert_close(teacher, mixed)
    for stage in ("train", "val", "test"):
        expected = metrics[f"{stage}/shade/loss"] + 0.25 * metrics[f"{stage}/auxiliary/loss"]
        if stage == "train":
            expected += metrics["train/distillation/loss"]
        assert metrics[f"{stage}/loss"] == pytest.approx(expected)


def test_resume_preserves_projection_moments_when_terms_are_reordered(
    classification_config: Callable[[], Path], tmp_path: Path
) -> None:
    config = _student_with_lora_teacher(classification_config())
    config.run.test = False
    config.data.max_samples = 1  # Same batch in each epoch, independent of shuffling.
    config.tasks["shade"].metrics = {}
    config.training.optimizer = ComponentConfig(target="AdamW", lr=0.001)
    config.training.scheduler = SchedulerConfig(target="StepLR", step_size=1, gamma=0.5)

    def train_until(epochs: int, directory: str) -> Path:
        config.training.max_epochs = epochs
        config.run.output_dir = tmp_path / directory
        config.callbacks["checkpoint"] = ComponentConfig(
            target="ModelCheckpoint", dirpath=str(config.run.output_dir), save_top_k=0, save_last=True
        )
        run_experiment(config)
        return config.run.output_dir / "last.ckpt"

    reference = torch.load(train_until(2, "continuous"), map_location="cpu", weights_only=True)
    config.run.resume = train_until(1, "interrupted")
    assert config.distillation is not None
    config.distillation.terms = dict(reversed(config.distillation.terms.items()))
    resumed = torch.load(train_until(2, "resumed"), map_location="cpu", weights_only=True)
    assert resumed["global_step"] == reference["global_step"] == 2
    assert resumed["lr_schedulers"] == reference["lr_schedulers"]
    assert resumed["lr_schedulers"][0]["last_epoch"] == 2
    for key in ("current_model_state", "state_dict"):
        torch.testing.assert_close(resumed[key], reference[key])
    expected = reference["optimizer_states"][0]["state"]
    actual = resumed["optimizer_states"][0]["state"]
    moments = [state["exp_avg"] for state in expected.values() if state["exp_avg"].shape == (6, 4)]
    assert len(moments) == 2 and not torch.equal(*moments)
    torch.testing.assert_close(actual, expected)


def test_descriptor_without_ids_trains_from_an_inline_backbone_and_exports(
    classification_config: Callable[[], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = timm.create_model
    requests: list[str] = []

    def offline_model(model_name: str, *, pretrained: bool, **kwargs: Any) -> nn.Module:
        assert pretrained
        requests.append(model_name)
        return original(model_name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, "create_model", offline_model)
    raw = load_raw_config(classification_config())
    raw["run"]["test"] = False
    raw["training"].update(limit_val_batches=0, precision="bf16-mixed")
    raw["model"] = {"_target_": f"{__name__}.TinyImageModel", "width": 4}
    raw["tasks"] = {
        "descriptor": {
            "_target_": "metric_learning",
            "target_encoder": {"_target_": "identity", "column": None},
            "weight": 0.0,
            "embedding_dim": 512,
        }
    }
    raw["distillation"] = {
        "teacher": {"model": {"_target_": "timm", "model_name": "resnet18", "pretrained": True}},
        "terms": {
            "alignment": {
                "student": {"task": "descriptor"},
                "teacher": {"feature": "pooled"},
                "loss": {"_target_": "cosine_distance"},
            }
        },
    }
    raw["callbacks"]["checkpoint"] = {
        "_target_": "ModelCheckpoint",
        "dirpath": str(tmp_path),
        "save_last": True,
        "save_top_k": 0,
    }
    config = ExperimentConfig.model_validate(raw)
    torch.manual_seed(config.run.seed)
    initial = build_export(config).model.get_parameter("heads.descriptor.fc.weight").detach().clone()
    result = run_experiment(config)
    assert result.metrics["train/loss"] == pytest.approx(result.metrics["train/distillation/alignment"])
    assert "val/loss" not in result.metrics
    checkpoint = tmp_path / "last.ckpt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"]
    assert not torch.equal(initial, state["model.heads.descriptor.fc.weight"])
    assert all(key.startswith("model.") for key in state)
    config.export["script"] = ComponentConfig(target="torchscript")
    manifest = export_checkpoint(config, checkpoint=checkpoint, output_dir=tmp_path / "export")
    assert requests == ["resnet18"]
    assert manifest.outputs[0].name == "descriptor"
    assert manifest.outputs[0].mode == "normalize"
    (features,) = TorchScriptExporter().load(tmp_path / "export/model.pt")((torch.rand(3, 3, 16, 16),))
    assert features.shape == (3, 512)
    torch.testing.assert_close(features.norm(dim=1), torch.ones(3))
