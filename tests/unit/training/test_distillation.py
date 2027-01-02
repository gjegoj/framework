"""Online distillation through the training module, checkpoint state and parameter groups."""

from unittest.mock import Mock, call, patch

import pytest
import torch
from torch import Tensor, nn
from torchmetrics import MeanAbsoluteError

from mlfw.callbacks import EMA
from mlfw.core import Batch, ConfigError, ModelError, ModelOutput, TargetInfo
from mlfw.tasks import RegressionTask
from mlfw.training import Distillation, DistillationTerm, TrainingModule


class _Scorer(nn.Module):
    def __init__(self, scale: float = 2.0) -> None:
        super().__init__()
        self.heads = nn.ModuleDict({"score": nn.Linear(1, 1, bias=False)})
        nn.init.constant_(self.get_parameter("heads.score.weight"), scale)
        self.calls: list[tuple[Tensor, bool]] = []

    def forward(self, inputs: dict[str, Tensor]) -> ModelOutput:
        image = inputs["image"]
        self.calls.append((image, torch.is_grad_enabled()))
        score = self.heads["score"](image)
        return ModelOutput(outputs={"score": score}, features={"embedding": score, "pooled": score})


def _score(output: ModelOutput) -> Tensor:
    return output.outputs["score"]


def _task(weight: float) -> RegressionTask:
    task = RegressionTask(TargetInfo("score", num_outputs=1), weight=weight)
    task.set_loss()
    return task


def _batch() -> Batch:
    return Batch(inputs={"image": torch.tensor([[1.0], [2.0]])}, targets={"score": torch.zeros(2)}, size=2)


def test_student_and_teacher_run_once_and_report_independent_weighted_losses() -> None:
    student, teacher = _Scorer(), _Scorer(5.0)
    distillation = Distillation(
        teacher=teacher,
        terms={
            "squared": DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss(), weight=0.5),
            "absolute": DistillationTerm(student=_score, teacher=_score, loss=nn.L1Loss(), weight=2.0),
        },
    )
    module = TrainingModule(model=student, tasks={"score": _task(0.25)}, distillation=distillation)
    batch = _batch()
    module.train()
    with patch.object(module, "log") as log:
        loss = module.training_step(batch, 0)
        loss.backward()
        module.validation_step(batch, 0)
        module.test_step(batch, 0)
    assert len(student.calls) == 3
    assert teacher.calls == [(batch.inputs["image"], False)]
    assert teacher.calls[0][0] is student.calls[0][0]
    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())
    assert loss.item() == 22.75
    gradient = student.get_parameter("heads.score.weight").grad
    assert gradient is not None and gradient.item() == -8.0
    logged = {call.args[0]: call for call in log.call_args_list}
    assert {key: call.args[1].item() for key, call in logged.items()} == {
        "train/score/loss": 10.0,
        "train/distillation/squared": 22.5,
        "train/distillation/absolute": 4.5,
        "train/distillation/loss": 20.25,
        "train/loss": 22.75,
        "val/score/loss": 10.0,
        "val/loss": 2.5,
        "test/score/loss": 10.0,
        "test/loss": 2.5,
    }
    assert not logged["train/distillation/squared"].args[1].requires_grad
    for event in logged.values():
        assert event.kwargs["sync_dist"] is True
        assert event.kwargs["batch_size"] == 2


def test_training_without_labels_skips_empty_eval() -> None:
    student, teacher = _Scorer(), _Scorer(5.0)
    term = DistillationTerm(
        student=lambda output: output.features["embedding"],
        teacher=lambda output: output.features["pooled"],
        loss=nn.MSELoss(),
    )
    distillation = Distillation(teacher=teacher, terms={"vector": term})
    module = TrainingModule(model=student, tasks={}, distillation=distillation)
    batch = Batch(inputs=_batch().inputs, size=2)
    with patch.object(module, "log") as log:
        loss = module.training_step(batch, 0)
        loss.backward()
        log.reset_mock()
        module.validation_step(batch, 0)
        module.test_step(batch, 0)
        log.assert_not_called()
    assert student.calls == [(batch.inputs["image"], True)]
    assert teacher.calls == [(batch.inputs["image"], False)]
    assert loss.item() == 22.5
    gradient = student.get_parameter("heads.score.weight").grad
    assert gradient is not None and gradient.item() == -15.0


@pytest.mark.parametrize("with_teacher", [True, False])
def test_zero_weight_keeps_per_task_measurements_without_an_aggregate_eval_loss(with_teacher: bool) -> None:
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss())
    module = TrainingModule(
        model=_Scorer(),
        tasks={"score": _task(0.0)},
        distillation=Distillation(teacher=_Scorer(5.0), terms={"scores": term}) if with_teacher else None,
        metrics={"score": {None: {"mae": MeanAbsoluteError()}}},
    )
    with patch.object(module, "log") as log:
        if with_teacher:
            assert module.training_step(_batch(), 0).item() == 22.5
            log.reset_mock()
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()
        module.test_step(_batch(), 0)
        module.on_test_epoch_end()
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == {
        "val/score/loss": 10.0,
        "val/score/mae": 3.0,
        "test/score/loss": 10.0,
        "test/score/mae": 3.0,
    }


def test_projection_is_shared_in_optimizer_and_copied_by_ema_while_teacher_is_excluded() -> None:
    student, teacher = _Scorer(), _Scorer(5.0)
    task = _task(1.0)
    task.lr = 0.1
    projection = nn.Linear(1, 1, bias=False)
    nn.init.ones_(projection.weight)
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss(), projection=projection)
    module = TrainingModule(
        model=student,
        tasks={"score": task},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.01),
        distillation=Distillation(teacher=teacher, terms={"scores": term}),
    )
    optimizer = module.configure_optimizers()
    assert [(group["name"], group["lr"]) for group in optimizer.param_groups] == [("shared", 0.01), ("score", 0.1)]
    score_weight = student.get_parameter("heads.score.weight")
    assert [id(p) for p in optimizer.param_groups[0]["params"]] == [id(projection.weight)]
    assert [id(p) for p in optimizer.param_groups[1]["params"]] == [id(score_weight)]
    assert set(module.state_dict()) == {"model.heads.score.weight", "distillation.terms.scores.projection.weight"}
    assert set(module.parameters()) == {projection.weight, score_weight}

    ema = EMA()
    ema.setup(Mock(), module, "fit")
    assert ema._average_model is not None
    averaged = ema._average_model.module.get_submodule("distillation")
    assert isinstance(averaged, Distillation)
    assert averaged._teacher.model is teacher
    assert averaged.get_parameter("terms.scores.projection.weight").data_ptr() != projection.weight.data_ptr()

    with patch.object(module, "log"):
        module.training_step(_batch(), 0).backward()
    optimizer.step()
    assert projection.weight.item() == pytest.approx(1.3)


def test_weights_only_checkpoint_stores_ema_projection_and_excludes_teacher() -> None:
    projection = nn.Linear(1, 1, bias=False)
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss(), projection=projection)
    module = TrainingModule(model=_Scorer(), tasks={}, distillation=Distillation(teacher=_Scorer(), terms={"x": term}))
    ema = EMA(decay=0.5)
    trainer = Mock(callbacks=[ema], current_epoch=0)
    ema.setup(trainer, module, "fit")
    for step, value in enumerate((1.0, 3.0), start=1):
        nn.init.constant_(projection.weight, value)
        trainer.global_step = step
        ema.on_train_batch_end(trainer, module, None, _batch(), step - 1)

    checkpoint = {"state_dict": module.state_dict()}
    with patch.object(module, "_trainer", trainer):
        module.on_save_checkpoint(checkpoint)
    weights = checkpoint["state_dict"]
    assert set(weights) == {"model.heads.score.weight", "distillation.terms.x.projection.weight"}
    assert weights["distillation.terms.x.projection.weight"].item() == 2.0
    assert projection.weight.item() == 3.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_amp_preserves_autocast_for_models_and_projection_and_computes_distance_in_fp32(dtype: torch.dtype) -> None:
    class CheckedDistance(nn.Module):
        def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
            assert not torch.is_autocast_enabled("cpu")
            assert student.dtype == teacher.dtype == torch.float32
            return (student - teacher).square().mean()

    student, teacher = _Scorer(), _Scorer(5.0)
    normalization = nn.BatchNorm1d(1)
    teacher.heads["score"] = nn.Sequential(teacher.heads["score"], normalization)
    projection = nn.Linear(1, 1, bias=False)
    nn.init.ones_(projection.weight)
    term = DistillationTerm(student=_score, teacher=_score, loss=CheckedDistance(), projection=projection)
    module = TrainingModule(model=student, tasks={}, distillation=Distillation(teacher=teacher, terms={"scores": term}))
    dtypes: list[torch.dtype] = []
    for layer in (student.heads["score"], teacher.heads["score"], projection):
        layer.register_forward_hook(lambda module, inputs, output: dtypes.append(output.dtype))
    module.train()
    with patch.object(module, "log"), torch.autocast("cpu", dtype=dtype):
        loss = module.training_step(_batch(), 0)
    loss.backward()
    assert dtypes == [dtype] * 3
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(22.5)
    assert projection.weight.grad is not None and projection.weight.grad.item() == -30.0
    assert normalization.num_batches_tracked is not None and normalization.num_batches_tracked.item() == 0


def test_teacher_moves_only_on_device_change_and_returns_to_cpu_at_fit_teardown() -> None:
    teacher = _Scorer()
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss())
    distillation = Distillation(teacher=teacher, terms={"scores": term})
    module = TrainingModule(model=_Scorer(), tasks={}, distillation=distillation)
    with patch.object(teacher, "to") as move:
        distillation._teacher.to(torch.device("cuda:1"))
        distillation._teacher.to(torch.device("cuda:1"))
        module.teardown("validate")
        move.assert_called_once_with(torch.device("cuda:1"))
        module.teardown("fit")
    assert move.call_args_list == [call(torch.device("cuda:1")), call(torch.device("cpu"))]


@pytest.mark.parametrize(
    ("teacher_tensor", "error"),
    [
        (torch.zeros(2, 1), r"\(2, 3\).*\(2, 1\)"),
        (torch.zeros(2, 3, dtype=torch.int64), "float"),
        (torch.zeros(2, 3, device="meta"), "device"),
    ],
)
def test_invalid_target_errors_name_the_term(teacher_tensor: Tensor, error: str) -> None:
    term = DistillationTerm(student=_score, teacher=lambda output: teacher_tensor, loss=nn.MSELoss())
    distillation = Distillation(teacher=_Scorer(), terms={"scores": term})
    with pytest.raises(ModelError, match=rf"distillation\.terms\.scores.*{error}"):
        distillation(ModelOutput({"score": torch.zeros(2, 3)}), _batch().inputs)


def test_empty_feature_maps_cannot_silently_return_nan() -> None:
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss())
    empty = ModelOutput({"score": torch.empty(2, 3, 0, 0)})
    with pytest.raises(ModelError, match="nonempty"):
        term(empty, empty)


def test_non_scalar_loss_is_rejected() -> None:
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss(reduction="none"))
    distillation = Distillation(teacher=_Scorer(), terms={"scores": term})
    with pytest.raises(ModelError, match=r"distillation\.terms\.scores.*scalar"):
        distillation(ModelOutput({"score": torch.zeros(2, 1)}), _batch().inputs)


def test_invalid_term_name_is_rejected() -> None:
    term = DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss())
    with pytest.raises(ConfigError, match="term"):
        Distillation(teacher=_Scorer(), terms={"eval": term})


def test_empty_terms_are_rejected() -> None:
    with pytest.raises(ConfigError, match="at least one term"):
        Distillation(teacher=_Scorer(), terms={})


@pytest.mark.parametrize("bad_weight", [0, -0.5, float("nan"), float("inf")])
def test_non_positive_or_non_finite_weight_is_rejected(bad_weight: float) -> None:
    with pytest.raises(ConfigError, match="weight"):
        DistillationTerm(student=_score, teacher=_score, loss=nn.MSELoss(), weight=bad_weight)
