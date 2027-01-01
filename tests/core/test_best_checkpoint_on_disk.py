"""A process that dies while the best checkpoint is written keeps a usable run.

The best weights were written over the previous ones, in a thread, while the
loop already saved a ``resume.pt`` naming the new epoch as the best (ADR-092).
A kill in between lost both: the file was cut, and the continued run finished,
dropped its state and only then failed to read its checkpoint.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.core.test_failed_fit import (
    _anomaly,
    _classification,
    _only_run,
    _regression,
    _segmentation,
    _stop_at,
    _torchvision,
)
from visionforge.core.cancellation import CancellationToken
from visionforge.core.resume import resume_path
from visionforge.core.trainer import Trainer


def _stopped_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any) -> Path:
    """A run stopped at epoch 1 whose next epoch is sure to be the best so far."""
    task(tmp_path, monkeypatch)(**_stop_at(1))
    run_dir, _ = _only_run(tmp_path)
    state = torch.load(resume_path(run_dir), weights_only=True)
    higher_is_better = task in (_segmentation, _torchvision)
    state["best_metric"] = -1.0 if higher_is_better else float("inf")
    torch.save(state, resume_path(run_dir))
    return run_dir


@pytest.mark.parametrize(
    "task", [_classification, _regression, _segmentation, _anomaly, _torchvision]
)
def test_a_best_checkpoint_cut_halfway_leaves_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    run_dir = _stopped_run(tmp_path, monkeypatch, task)
    [best] = run_dir.rglob("best*.pt*")
    before = best.read_bytes()
    save = torch.save

    def cut(obj: Any, target: Any, *args: Any, **kwargs: Any) -> None:
        if not Path(target).name.startswith("best"):
            save(obj, target, *args, **kwargs)
            return
        whole = io.BytesIO()
        save(obj, whole)
        Path(target).write_bytes(whole.getvalue()[: whole.tell() // 2])
        raise OSError("no space left on device")

    monkeypatch.setattr(torch, "save", cut)
    with pytest.raises(OSError, match="no space left"):
        task(tmp_path, monkeypatch)(resume_dir=run_dir)

    assert best.read_bytes() == before
    assert [p.name for p in best.parent.glob("best*")] == [best.name]


@pytest.mark.parametrize("task", [_classification, _regression, _segmentation])
def test_a_best_the_kill_kept_off_the_disk_comes_back_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: Any
) -> None:
    """``resume.pt`` named its own epoch the best before the weights landed."""
    task(tmp_path, monkeypatch)(**_stop_at(1))
    run_dir, _ = _only_run(tmp_path)
    best = run_dir / "best_model.pth"
    weights = torch.load(best, weights_only=True)
    state = torch.load(resume_path(run_dir), weights_only=True)
    assert state["best_epoch"] == state["epoch"] == 1
    best.write_bytes(best.read_bytes()[:100])
    token = CancellationToken()
    token.cancel()

    task(tmp_path, monkeypatch)(resume_dir=run_dir, cancel_token=token)

    restored = torch.load(best, weights_only=True)
    assert restored.keys() == weights.keys()
    assert all(torch.equal(restored[name], weights[name]) for name in weights)


def test_the_next_epoch_waits_for_the_best_still_being_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its ``resume.pt`` holds its own weights: it could not give the best back."""
    written: list[str] = []
    save = torch.save

    def slow_best(obj: Any, target: Any, *args: Any, **kwargs: Any) -> None:
        name = Path(target).name.split(".")[0]
        if name == "best_model":
            time.sleep(0.5)
        save(obj, target, *args, **kwargs)
        written.append(name)

    losses = iter([1.0, 2.0])
    monkeypatch.setattr(torch, "save", slow_best)
    monkeypatch.setattr(Trainer, "_eval_epoch", lambda *a: (next(losses), 0.5))

    _classification(tmp_path, monkeypatch)(**_stop_at(2))

    # Epoch 1's two files may land in any order; epoch 2's comes after both.
    assert sorted(written[:2]) == ["best_model", "resume"]
    assert written[2:] == ["resume"]
