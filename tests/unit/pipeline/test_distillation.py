"""Distillation assembly, output semantics and isolation of inference paths."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import segmentation_models_pytorch as smp
import timm
import torch
from PIL import Image
from torch import Tensor, nn

from mlfw.callbacks import Freeze
from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    HeadConfig,
    ModelConfig,
    SchedulerConfig,
    TaskConfig,
    format_config_yaml,
)
from mlfw.core import ConfigError, Layout, TensorInfo
from mlfw.losses import DistillationLoss, LogitKLLoss
from mlfw.models import ImageModel
from mlfw.pipeline import validate_experiment
from mlfw.pipeline.build import build_experiment, build_export, build_test
from mlfw.tasks import ClassificationTask
from unit.pipeline.test_build import VectorModel, _image_classification_config, _mask_config, make_config, routed_config


def _teacher(config: ExperimentConfig) -> dict[str, Path]:
    """Save just enough to reconstruct all model heads. Training dependencies are deliberately unavailable."""
    directory = config.run.output_dir.parent
    checkpoint = directory / "teacher.ckpt"
    path = directory / "teacher.yaml"
    built = build_experiment(config)
    torch.save({"state_dict": built.training_module.state_dict()}, checkpoint)
    saved = config.model_copy(deep=True)
    saved.data.source = ComponentConfig(target="missing_dataset")
    saved.training.optimizer = ComponentConfig(target="missing_optimizer")
    for task in saved.tasks.values():
        task.loss = ComponentConfig(target="missing_loss")
    path.write_text(format_config_yaml(saved))
    return {"config": path, "checkpoint": checkpoint}


def _with_kd(config: ExperimentConfig, teacher: dict[str, Any], **terms: dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {**config.model_dump(), "distillation": {"teacher": teacher, "terms": terms}}
    )


def test_kd_without_gt_trains_only_selected_outputs_and_keeps_carryover_frozen(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    teacher = _teacher(config)
    task = TaskConfig(
        target="classification",
        target_encoder=ComponentConfig(target="label", classes=["negative", "positive"], column=None),
        weight=0.0,
    )
    config.tasks = {"species": task, "retained": task.model_copy(deep=True)}
    source = {"student": {"task": "species"}, "teacher": {"task": "label"}}
    config = _with_kd(
        config,
        teacher,
        logits={**source, "loss": {"_target_": "logit_kl", "temperature": 2.0}},
        match={**source, "loss": {"_target_": "mse"}, "weight": 0.1},
    )
    built = build_experiment(config)
    assert not built.training_module.tasks
    assert [cb.modules for cb in built.callbacks if isinstance(cb, Freeze)] == [("heads.retained",)]
    batch = next(iter(built.data.train_dataloader()))
    assert not batch.targets
    with patch.object(built.training_module, "log"):
        loss = built.training_module.training_step(batch, 0)
    loss.backward()
    grad = built.model.get_parameter("heads.species.fc.weight").grad
    assert grad is not None and grad.norm() > 0
    assert built.model.get_parameter("heads.retained.fc.weight").grad is None

    config.callbacks["anneal"] = ComponentConfig(target="anneal", task="species", parameter="weight", start=0, end=1)
    with pytest.raises(ConfigError, match=r"species.*cannot be annealed"):
        build_experiment(config)


@pytest.mark.parametrize(
    ("task", "encoder", "mode"),
    [
        ("binary_classification", "label", "binary"),
        ("multilabel", "multilabel", "multilabel"),
        ("binary_segmentation", "mask", "binary"),
        ("segmentation", "mask", "multiclass"),
    ],
)
def test_logit_kl_uses_task_mode_without_ground_truth(tmp_path: Path, task: str, encoder: str, mode: str) -> None:
    if encoder == "mask":
        config = _mask_config(tmp_path)
        config.run.output_dir = tmp_path / "run"
        Image.new("L", (3, 2), 1).save(tmp_path / "photo.png")
        key, column = "seg", "img"
    else:
        config = make_config(tmp_path)
        key, column = "label", "label"
    declaration = config.tasks[key]
    declaration.target = task
    declaration.metrics = {}
    classes = ["negative", "positive"]
    declaration.target_encoder = ComponentConfig(target=encoder, column=column, classes=classes)
    teacher = _teacher(config)
    declaration.target_encoder = ComponentConfig(target=encoder, column=None, classes=classes)
    declaration.weight = 0.0
    pair = {"student": {"task": key}, "loss": {"_target_": "logit_kl"}}
    built = build_experiment(_with_kd(config, teacher, pair=pair))
    distance = built.training_module.get_submodule("distillation.terms.pair.loss")
    assert isinstance(distance, LogitKLLoss) and distance.mode == mode
    batch = next(iter(built.data.train_dataloader()))
    assert not batch.targets
    with patch.object(built.training_module, "log"):
        built.training_module.training_step(batch, 0).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in built.model.parameters())


def test_validate_skips_files_while_standalone_test_and_export_ignore_kd_components(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = ComponentConfig(target="random", val_size=0.25, test_size=0.25)
    config.tasks["label"].weight = 0.0
    teacher = {"config": tmp_path / "missing.yaml", "checkpoint": tmp_path / "missing.ckpt"}
    term = {"student": {"task": "label"}, "loss": {"_target_": "logit_kl"}}
    validate_experiment(_with_kd(config, teacher, soft=term))
    term["loss"] = {"_target_": "missing_loss"}
    student = _with_kd(config, teacher, soft=term)
    with pytest.raises(ConfigError, match=r"distillation\.terms\.soft\.loss"):
        validate_experiment(student)
    assert build_test(student).training_module.distillation is None
    assert list(build_export(student).model.heads) == ["label"]
    student.tasks["label"] = TaskConfig(
        target="classification",
        target_encoder=ComponentConfig(target="label", classes=["a", "b"], column=None),
        weight=0.0,
    )
    with pytest.raises(ConfigError, match=r"Test evaluation.*loss"):
        build_test(student)


@pytest.mark.parametrize("target", ["ReduceLROnPlateau", "ModelCheckpoint", "EarlyStopping"])
def test_missing_validation_loss_cannot_be_monitored(tmp_path: Path, target: str) -> None:
    config = make_config(tmp_path)
    config.tasks["label"].weight = 0.0
    if target == "ReduceLROnPlateau":
        config.training.scheduler = SchedulerConfig(target=target, monitor="val/loss")
    else:
        config.callbacks["watch"] = ComponentConfig(target=target, monitor="val/loss")
    config = _with_kd(
        config,
        {"config": "missing.yaml", "checkpoint": "missing.ckpt"},
        soft={"student": {"task": "label"}, "loss": {"_target_": "mse"}},
    )
    with pytest.raises(ConfigError, match=r"val/loss"):
        validate_experiment(config)


@pytest.mark.parametrize(
    ("model", "feature", "error"),
    [
        ({"_target_": "timm", "model_name": "resnet18"}, "pooled", "pretrained"),
        ({"_target_": "smp", "arch": "Unet"}, "pooled", "encoder_weights"),
        ({"_target_": "smp", "arch": "Unet", "encoder_weights": "imagenet"}, "decoder", "decoder"),
        (
            {"_target_": "smp", "arch": "Unet", "encoder_weights": "imagenet", "features": {"last": "decoder.fuse"}},
            "last",
            "decoder",
        ),
    ],
)
def test_inline_teacher_rejects_random_weights_before_loading(
    tmp_path: Path, model: dict[str, Any], feature: str, error: str
) -> None:
    config = _with_kd(
        make_config(tmp_path),
        {"model": model},
        latent={"student": {"feature": "pooled"}, "teacher": {"feature": feature}, "loss": {"_target_": "mse"}},
    )
    with pytest.raises(ConfigError, match=error):
        validate_experiment(config)


@pytest.mark.parametrize(
    ("term", "error"),
    [
        ({"student": {"feature": "pool"}}, r"student.feature.*pool.*Available:.*embedding.*pooled"),
        ({"student": {"task": "unknown"}}, r"student.task.*unknown.*Available:.*label"),
        ({"teacher": {"task": "unknown"}}, r"teacher.task.*unknown.*Available:.*label"),
        ({"teacher": {"feature": "pooled"}}, "task"),
        ({"projection": {"_target_": "linear"}}, "projection"),
        ({"loss": {"_target_": "torch.nn.CrossEntropyLoss"}}, "CrossEntropyLoss"),
        ({"loss": {"_target_": "mse", "reduction": "none"}}, "reduction"),
        ({"loss": {"_target_": "cosine_distance"}}, "cosine_distance"),
    ],
)
def test_invalid_pairs_report_term_and_mismatch(tmp_path: Path, term: dict[str, Any], error: str) -> None:
    config = make_config(tmp_path)
    declaration = {"student": {"task": "label"}, "loss": {"_target_": "mse"}, **term}
    with pytest.raises(ConfigError, match=rf"distillation\.terms\.pair.*{error}"):
        build_experiment(_with_kd(config, _teacher(config), pair=declaration))


def test_equal_width_logits_require_matching_vocabulary_and_representation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    teacher = _teacher(config)
    task = config.tasks["label"]
    task.target_encoder = ComponentConfig(target="label", classes=["positive", "negative"], column="label")
    term = {"student": {"task": "label"}, "loss": {"_target_": "logit_kl"}}
    with pytest.raises(ConfigError, match=r"pair.*classes.*positive"):
        build_experiment(_with_kd(config, teacher, pair=term))
    task.target_encoder = ComponentConfig(target="label", classes=["negative", "positive"], column="label")
    task.head = HeadConfig(target="cosine")
    with pytest.raises(ConfigError, match=r"pair.*cosine"):
        build_experiment(_with_kd(config, teacher, pair=term))
    with pytest.raises(ConfigError, match=r"pair.*cosine"):
        build_experiment(_with_kd(config, _teacher(config), pair=term))


@pytest.mark.parametrize("kind", ["regression", "binned_regression"])
def test_regression_distances_respect_ranges_and_bin_grids(tmp_path: Path, kind: str) -> None:
    config = make_config(tmp_path)
    config.tasks = {
        "size": TaskConfig.model_validate(
            {
                "_target_": kind,
                "target_encoder": {"_target_": "continuous", "column": "feature", "value_range": [-2, 2]},
                **({"num_bins": 4} if kind == "binned_regression" else {}),
            }
        )
    }
    teacher = _teacher(config)
    term = {"student": {"task": "size"}, "loss": {"_target_": "huber"}}
    built = build_experiment(_with_kd(config, teacher, distance=term))
    batch = next(iter(built.data.train_dataloader()))
    kd = built.training_module.distillation
    assert kd is not None
    kd(built.model(batch.inputs), batch.inputs).loss.backward()
    assert built.model.get_parameter("heads.size.fc.weight").grad is not None
    with pytest.raises(ConfigError, match=r"distance.*logit_kl"):
        build_experiment(_with_kd(config, teacher, distance={**term, "loss": {"_target_": "logit_kl"}}))
    if kind == "binned_regression":
        config.tasks["size"].num_bins = 8
        with pytest.raises(ConfigError, match="bin_centers"):
            build_experiment(_with_kd(config, teacher, distance=term))
    config.tasks["size"].target_encoder = ComponentConfig(target="continuous", column="feature", value_range=[-3, 3])
    with pytest.raises(ConfigError, match="value_range"):
        build_experiment(_with_kd(config, teacher, distance=term))


class _CustomDistillLoss(DistillationLoss):
    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        return (student - teacher).pow(4).mean()


class _CustomClassificationTask(ClassificationTask):
    pass


def test_custom_distillation_loss_works_while_incompatible_builtins_are_rejected(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    teacher = _teacher(config)
    custom = {
        "student": {"task": "label"},
        "loss": {"_target_": f"{__name__}._CustomDistillLoss"},
    }
    built = build_experiment(_with_kd(config, teacher, custom=custom))
    batch = next(iter(built.data.train_dataloader()))
    with patch.object(built.training_module, "log"):
        built.training_module.training_step(batch, 0).backward()
    grad = built.model.get_parameter("heads.label.fc.weight").grad
    assert grad is not None and torch.isfinite(grad).all()

    with pytest.raises(ConfigError, match=r"KLDivLoss.*logit_kl"):
        build_experiment(
            _with_kd(config, teacher, bad={"student": {"task": "label"}, "loss": {"_target_": "torch.nn.KLDivLoss"}})
        )
    with pytest.raises(ConfigError, match=r"DiceLoss.*DistillationLoss"):
        build_experiment(_with_kd(config, teacher, bad={"student": {"task": "label"}, "loss": {"_target_": "dice"}}))


def test_model_hooks_are_probed_and_share_the_training_forward(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.model.features = {"first.layer": "encoder"}
    config.tasks["label"].head = HeadConfig(target="linear")
    teacher = _teacher(config)
    kd_config = _with_kd(
        config,
        teacher,
        early={"student": {"feature": "first.layer"}, "loss": {"_target_": "mse"}},
    )
    built = build_experiment(kd_config)
    assert isinstance(built.model, VectorModel)
    assert built.model.calls == 1
    assert built.model.training and built.model.encoder.training
    module = built.training_module
    with patch.object(module, "log"):
        module.training_step(next(iter(built.data.train_dataloader())), 0).backward()
    assert built.model.calls == 2


def test_classification_subclass_can_distill_from_base_classification_task(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    teacher = _teacher(config)
    config.tasks["label"].target = f"{__name__}._CustomClassificationTask"
    term = {"student": {"task": "label"}, "loss": {"_target_": "logit_kl"}}
    built = build_experiment(_with_kd(config, teacher, logits=term))
    batch = next(iter(built.data.train_dataloader()))
    with patch.object(built.training_module, "log"):
        built.training_module.training_step(batch, 0).backward()
    grad = built.model.get_parameter("heads.label.fc.weight").grad
    assert grad is not None and grad.norm() > 0


class _SpatialModel(ImageModel):
    def __init__(self, stride: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, kernel_size=1, stride=stride)

    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4), "unpooled": TensorInfo(Layout.SPATIAL, 4)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        spatial = self.encoder(images)
        return {"pooled": spatial.mean(dim=(2, 3)), "unpooled": spatial}


def test_pretrained_smp_encoder_spatial_projection_and_stride_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _image_classification_config(tmp_path)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(tmp_path / "img.png")
    config.model = ModelConfig(target=f"{__name__}._SpatialModel")
    native: nn.Module = smp.create_model("Unet", encoder_name="resnet18", encoder_weights=None)

    def offline_model(arch: str, *, encoder_name: str, encoder_weights: str, **kwargs: Any) -> nn.Module:
        assert (arch, encoder_name, encoder_weights) == ("Unet", "resnet18", "imagenet")
        return native

    monkeypatch.setattr(smp, "create_model", offline_model)
    teacher = {
        "model": {
            "_target_": "smp",
            "arch": "Unet",
            "encoder_name": "resnet18",
            "encoder_weights": "imagenet",
            "features": {"stage": "encoder.layer2"},
        }
    }
    feature = {
        "student": {"feature": "unpooled"},
        "teacher": {"feature": "stage"},
        "loss": {"_target_": "mse"},
        "projection": {"_target_": "conv"},
    }
    built = build_experiment(_with_kd(config, teacher, feature=feature))
    module = built.training_module
    weight = module.get_parameter("distillation.terms.feature.projection.conv.weight")
    assert weight.shape == (128, 4, 1, 1)
    with patch.object(module, "log"):
        module.training_step(next(iter(built.data.train_dataloader())), 0).backward()
    assert weight.grad is not None and weight.grad.norm() > 0
    config.model = ModelConfig(target=f"{__name__}._SpatialModel", stride=4)
    with pytest.raises(ConfigError, match=r"feature.*spatial sizes"):
        build_experiment(_with_kd(config, teacher, feature=feature))


def test_inline_teacher_accepts_checkpoint_path_and_custom_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _image_classification_config(tmp_path)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(tmp_path / "img.png")
    config.model = ModelConfig(target=f"{__name__}._SpatialModel")

    native_timm = timm.create_model("resnet18", pretrained=False, num_classes=0)
    timm_ckpt = tmp_path / "timm.pt"
    torch.save(native_timm.state_dict(), timm_ckpt)
    timm_teacher = {"model": {"_target_": "timm", "model_name": "resnet18", "checkpoint_path": str(timm_ckpt)}}
    validate_experiment(
        _with_kd(
            config,
            timm_teacher,
            feat={
                "student": {"feature": "pooled"},
                "teacher": {"feature": "pooled"},
                "loss": {"_target_": "mse"},
                "projection": {"_target_": "linear"},
            },
        )
    )

    native_smp: nn.Module = smp.create_model("Unet", encoder_name="resnet18", encoder_weights=None)
    smp_ckpt = tmp_path / "smp.pt"
    torch.save(native_smp.state_dict(), smp_ckpt)
    monkeypatch.setattr(smp, "create_model", lambda *args, **kwargs: native_smp)
    smp_teacher = {
        "model": {
            "_target_": "smp",
            "arch": "Unet",
            "encoder_name": "resnet18",
            "checkpoint_path": str(smp_ckpt),
        }
    }
    validate_experiment(
        _with_kd(
            config,
            smp_teacher,
            dec={
                "student": {"feature": "unpooled"},
                "teacher": {"feature": "decoder"},
                "loss": {"_target_": "mse"},
                "projection": {"_target_": "conv"},
            },
        )
    )

    custom_teacher = {"model": {"_target_": f"{__name__}._SpatialModel"}}
    built = build_experiment(
        _with_kd(
            config,
            custom_teacher,
            feat={"student": {"feature": "pooled"}, "teacher": {"feature": "pooled"}, "loss": {"_target_": "mse"}},
        )
    )
    assert built.training_module.distillation is not None


def test_selected_image_stream_must_match_between_student_and_teacher(tmp_path: Path) -> None:
    config = _image_classification_config(tmp_path)
    config.data.inputs["other"] = config.data.inputs["image"].model_copy()
    config.model = ModelConfig(target=f"{__name__}._SpatialModel", inputs="other")
    teacher = _teacher(config)
    config.model.inputs = "image"
    with pytest.raises(ConfigError, match="matching image inputs"):
        build_experiment(_with_kd(config, teacher, pair={"student": {"task": "label"}, "loss": {"_target_": "mse"}}))


def test_channels_last_applies_to_both_student_and_teacher_models(tmp_path: Path) -> None:
    config = _image_classification_config(tmp_path)
    teacher = _teacher(config)
    kd_config = _with_kd(
        config,
        teacher,
        logits={
            "student": {"task": "label"},
            "teacher": {"task": "label"},
            "loss": {"_target_": "logit_kl", "temperature": 2.0},
        },
    )
    kd_config.training.channels_last = True
    built = build_experiment(kd_config)
    assert isinstance(built.model, ImageModel) and built.model.channels_last is True
    assert built.training_module.distillation is not None
    teacher_model = built.training_module.distillation._teacher.model
    assert isinstance(teacher_model, ImageModel) and teacher_model.channels_last is True
    student_conv = next(m for m in built.model.modules() if isinstance(m, nn.Conv2d))
    teacher_conv = next(m for m in teacher_model.modules() if isinstance(m, nn.Conv2d))
    assert student_conv.weight.is_contiguous(memory_format=torch.channels_last)
    assert teacher_conv.weight.is_contiguous(memory_format=torch.channels_last)
