"""Unit tests for MetricLearningTask."""

import pytest
import torch

from mlfw.core import (
    CATALOG,
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import ArcFaceLoss
from mlfw.tasks import MetricLearningTask


def test_descriptor_without_ids_exports_but_cannot_train_against_identities() -> None:
    task = MetricLearningTask(TargetInfo("descriptor", has_target=False), embedding_dim=2, weight=0.0)
    assert task.output_info == TensorInfo(Layout.GLOBAL, 2)
    assert task.loss is None and not list(task.parameters())
    postprocess = task.resolve_export().postprocess
    assert postprocess is not None
    torch.testing.assert_close(postprocess(torch.tensor([[3.0, 4.0]])), torch.tensor([[0.6, 0.8]]))
    with pytest.raises(ConfigError, match="identit"):
        task.set_loss()
    with pytest.raises(ConfigError, match="identit"):
        task.set_loss(torch.nn.MSELoss())
    with pytest.raises(ConfigError, match="identit"):
        task.metric_kwargs()


def test_metric_learning_task_open_set_train_val_and_normalized_predictions() -> None:
    info = TargetInfo(name="identity", classes=("p0", "p1", "p2", "p3"), open_set=True)
    task = MetricLearningTask(info, embedding_dim=12)
    task.set_loss()

    assert CATALOG.registry("tasks").get("metric_learning") is MetricLearningTask
    assert isinstance(task.loss, ArcFaceLoss)
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=12)
    assert task.loss_kwargs() == {"num_classes": 4, "embedding_dim": 12}

    embeddings = torch.randn(4, 12, requires_grad=True)
    train_batch = Batch(inputs={}, size=4, targets={"identity": torch.tensor([0, 1, 2, 3])})
    train_out = ModelOutput(outputs={"identity": embeddings})

    train_res = task.compute_loss(train_out, train_batch, Stage.TRAIN)
    assert torch.isfinite(train_res.loss) and train_res.loss.item() > 0.0
    train_res.loss.backward()
    assert task.loss.prototypes.grad is not None

    # Open-set validation/test carry unseen IDs >= num_train_classes -> returns 0 loss without IndexError.
    val_batch = Batch(inputs={}, size=4, targets={"identity": torch.tensor([4, 4, 5, 5])})
    val_res = task.compute_loss(train_out, val_batch, Stage.VAL)
    assert val_res.loss.item() == 0.0

    # Gallery metric inputs are skipped on TRAIN and L2-normalized on VAL/TEST.
    assert task.metric_inputs(train_out, train_batch, Stage.TRAIN) is None
    pair = task.metric_inputs(train_out, val_batch, Stage.VAL)
    assert pair is not None
    norms = pair.preds.norm(dim=1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)
    assert pair.target.tolist() == [4, 4, 5, 5]
    assert torch.allclose(task.predict(embeddings).norm(dim=1), torch.ones(4), atol=1e-5)
    # Zero fp16 embedding stays finite in predict().
    assert torch.isfinite(task.predict(torch.zeros(2, 12, dtype=torch.float16))).all()


def test_open_set_evaluation_rejects_fractional_ids_before_converting_to_indices() -> None:
    task = MetricLearningTask(TargetInfo("identity", classes=("a", "b"), open_set=True), embedding_dim=2)
    task.set_loss()
    batch = Batch({}, size=2, targets={"identity": torch.tensor([0.1, 0.9])})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(DataError, match=r"identity.*integer"):
            evaluate(ModelOutput({"identity": torch.eye(2)}), batch, Stage.VAL)


def test_metric_learning_task_closed_set_loss_and_ignore_index_filtering() -> None:
    info = TargetInfo(name="identity", classes=("c0", "c1", "c2"), ignore_index=-100, open_set=False)
    task = MetricLearningTask(info, embedding_dim=8)
    task.set_loss()

    embeddings = torch.randn(4, 8, requires_grad=True)
    batch = Batch(inputs={}, size=4, targets={"identity": torch.tensor([0, 1, -100, 2])})
    output = ModelOutput(outputs={"identity": embeddings})

    # Closed-set validation computes real ArcFace loss (ignoring -100).
    val_res = task.compute_loss(output, batch, Stage.VAL)
    assert torch.isfinite(val_res.loss) and val_res.loss.item() > 0.0

    # metric_inputs filters out -100 so ignored samples never collapse into a fake shared identity.
    pair = task.metric_inputs(output, batch, Stage.VAL)
    assert pair is not None
    assert pair.preds.shape == (3, 8)
    assert pair.target.tolist() == [0, 1, 2]
    assert pair.row_indices is not None and pair.row_indices.tolist() == [0, 1, 3]

    all_ignored = Batch(inputs={}, size=4, targets={"identity": torch.tensor([-100, -100, -100, -100])})
    assert task.metric_inputs(output, all_ignored, Stage.VAL) is None


def test_metric_learning_rejects_multilabel_supervision_before_loss_setup() -> None:
    with pytest.raises(ConfigError, match=r"identity.*one.*index"):
        MetricLearningTask(TargetInfo("identity", classes=("a", "b"), num_outputs=2), embedding_dim=4)


def test_metric_learning_defers_trainable_prototypes_until_loss_selection() -> None:
    task = MetricLearningTask(TargetInfo("identity", classes=("a", "b"), open_set=True), embedding_dim=4)
    assert task.loss is None
    assert not list(task.parameters())
    with pytest.raises(ConfigError, match=r"identity.*set_loss"):
        task.compute_loss(
            ModelOutput(outputs={"identity": torch.ones(1, 4)}),
            Batch(inputs={}, size=1, targets={"identity": torch.tensor([2])}),
            Stage.VAL,
        )
    task.set_loss()
    assert isinstance(task.loss, ArcFaceLoss)
    assert task.get_parameter("loss.prototypes").shape == (2, 4)


def test_metric_learning_task_validation_errors() -> None:
    valid_info = TargetInfo(name="id", classes=("a", "b"), open_set=True)
    with pytest.raises(ConfigError, match="embedding_dim"):
        MetricLearningTask(valid_info, embedding_dim=0)
    with pytest.raises(ConfigError, match="embedding_dim"):
        MetricLearningTask(valid_info, embedding_dim=True)
    with pytest.raises(ConfigError, match="global"):
        MetricLearningTask(
            TargetInfo(name="id", classes=("a", "b"), geometry=Geometry.MASK),
            embedding_dim=8,
        )
    with pytest.raises(ConfigError, match="at least 2 identities"):
        MetricLearningTask(TargetInfo(name="id", num_outputs=4), embedding_dim=8)

    task = MetricLearningTask(valid_info, embedding_dim=8)
    task.set_loss()
    with pytest.raises(ModelError, match=r"\(B, 8\)"):
        task.compute_loss(
            ModelOutput(outputs={"id": torch.zeros(2, 4)}),
            Batch(inputs={}, size=2, targets={"id": torch.tensor([0, 1])}),
            Stage.TRAIN,
        )
