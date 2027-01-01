"""The collapse warning speaks of the checkpoint the run delivers (ADR-099).

The metrics, the evaluation and the exports read the best epoch. The check used
to read the last validation: a run that overfits early kept a checkpoint that
predicts one class and said nothing, and a run whose best checkpoint is right on
every image was called collapsed because a later epoch was.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from visionforge.core.cancellation import CancellationToken
from visionforge.core.segmentation_trainer import SegmentationTrainer
from visionforge.core.trainer import Trainer, TrainResult
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.segmentation_config import SegmentationConfig


class _Loaders:
    def __init__(self, train: TensorDataset, val: TensorDataset) -> None:
        self._train, self._val = train, val

    def train_loader(self) -> DataLoader[Any]:
        return DataLoader(self._train, batch_size=8, shuffle=True)

    def val_loader(self) -> DataLoader[Any]:
        return DataLoader(self._val, batch_size=8)


def _config(tmp_path: Path, **training: Any) -> ExperimentConfig:
    (tmp_path / "ds").mkdir(exist_ok=True)
    return ExperimentConfig.model_validate(
        {
            "name": "r",
            "task": "multiclass",
            "model": {"name": "resnet18", "num_classes": 2, "pretrained": False},
            "training": {"optimizer": "sgd", "batch_size": 8, "epochs": 8} | training,
            "data": {"base_dir": str(tmp_path / "ds"), "num_workers": 0},
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


X = torch.tensor([[-1.0], [1.0]]).repeat(8, 1)
Y = torch.tensor([0, 1]).repeat(8)
# Train and validation disagree, so the validation loss only rises.
OVERFITTING = _Loaders(TensorDataset(X, Y), TensorDataset(X, 1 - Y))
# Training images all of class 0: the last epoch collapses, the first does not.
COLLAPSING = _Loaders(TensorDataset(X, 0 * Y), TensorDataset(X, Y))


def _one_class_model() -> nn.Module:
    """Predicts class 0 whatever the input, until it trains past the first epoch."""
    model = nn.Linear(1, 2)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.tensor([0.5, 0.0]))
    return model


def _codes(result: TrainResult) -> list[str]:
    return [w["code"] for w in result.warnings]


def _classes_of_the_checkpoint(result: TrainResult) -> int:
    model = nn.Linear(1, 2)
    model.load_state_dict(torch.load(result.model_path, weights_only=True))
    return int(model(X).argmax(1).unique().numel())


def test_a_collapsed_best_checkpoint_is_reported(tmp_path: Path) -> None:
    result = Trainer(_config(tmp_path, learning_rate=0.2)).fit(
        _one_class_model(), OVERFITTING
    )

    assert result.best_epoch == 1
    assert _classes_of_the_checkpoint(result) == 1
    assert "collapsed_predictions" in _codes(result)


def test_a_healthy_best_checkpoint_is_not_called_collapsed(tmp_path: Path) -> None:
    model = nn.Linear(1, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-1.5], [1.5]]))
        model.bias.zero_()

    result = Trainer(_config(tmp_path, learning_rate=0.3)).fit(model, COLLAPSING)

    assert (result.best_epoch, result.history[0].val_accuracy) == (1, 1.0)
    assert result.history[-1].val_accuracy == 0.5
    assert "collapsed_predictions" not in _codes(result)


@pytest.mark.parametrize("epochs_left", [0, 2])
def test_a_continuation_that_never_improves_still_reads_the_best(
    tmp_path: Path, epochs_left: int
) -> None:
    """The best epoch ran in another process: its checkpoint is scored again."""
    token = CancellationToken()

    def stop(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end" and event["epoch"] == 6:
            token.cancel()

    config = _config(tmp_path, learning_rate=0.2)
    stopped = Trainer(config).fit(_one_class_model(), OVERFITTING, None, stop, token)
    assert (stopped.stopped, stopped.best_epoch) == (True, 1)
    run_dir = stopped.model_path.parent

    model = _one_class_model()
    again = CancellationToken()
    if epochs_left == 0:
        again.cancel()
    result = Trainer(config).fit(
        model, OVERFITTING, cancel_token=again, resume_dir=run_dir
    )

    assert (result.total_epochs, result.best_epoch) == (6 + epochs_left, 1)
    assert "collapsed_predictions" in _codes(result)
    # Scoring the checkpoint leaves the caller's model as the training left it.
    assert model(X).argmax(1).unique().numel() == 2


def _segmentation() -> tuple[nn.Module, _Loaders, torch.Tensor]:
    """A segmenter whose first epoch has the best mIoU and paints one class."""
    x = torch.ones(8, 1, 8, 8)
    x[..., :4] = -1
    target = torch.zeros(8, 8, 8, dtype=torch.long)
    target[:, :2, 5] = 1
    model = nn.Conv2d(1, 2, 1)
    with torch.no_grad():
        model.weight.zero_()
        assert model.bias is not None
        model.bias.copy_(torch.tensor([0.5, 0.0]))
    train = TensorDataset(x, (x[:, 0] > 0).long())
    return model, _Loaders(train, TensorDataset(x, target)), x


def _segmentation_config(tmp_path: Path) -> SegmentationConfig:
    return SegmentationConfig.model_validate(
        {
            "name": "s",
            "model": {"name": "unet", "num_classes": 2, "pretrained": False},
            "data": {"base_dir": str(tmp_path)},
            "training": {"epochs": 6, "optimizer": "sgd", "learning_rate": 0.2},
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


def test_a_collapsed_best_segmentation_is_reported(tmp_path: Path) -> None:
    model, data, x = _segmentation()

    result = SegmentationTrainer(_segmentation_config(tmp_path)).fit(model, data)

    assert model(x).argmax(1).unique().numel() == 2  # the last epoch paints two
    model.load_state_dict(torch.load(result.model_path, weights_only=True))
    assert model(x).argmax(1).unique().numel() == 1
    assert "collapsed_segmentation" in [w["code"] for w in result.warnings]


def test_a_segmentation_continuation_still_reads_the_best(tmp_path: Path) -> None:
    token = CancellationToken()

    def stop(event: dict[str, Any]) -> None:
        if event["event"] == "epoch_end" and event["epoch"] == 5:
            token.cancel()

    config = _segmentation_config(tmp_path)
    model, data, x = _segmentation()
    stopped = SegmentationTrainer(config).fit(model, data, None, stop, token)
    best = stopped.best_epoch

    model, data, x = _segmentation()
    result = SegmentationTrainer(config).fit(
        model, data, resume_dir=stopped.model_path.parent
    )

    assert (result.total_epochs, result.best_epoch) == (6, best)
    assert "collapsed_segmentation" in [w["code"] for w in result.warnings]
    assert model(x).argmax(1).unique().numel() == 2
