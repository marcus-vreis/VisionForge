import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

from visionforge.core.trainer import (
    EpochResult,
    Trainer,
    TrainResult,
    _seed_everything,
)
from visionforge.core.training_loop import EpochState, NonFiniteMetricError
from visionforge.models.factory import load_local_weights
from visionforge.utils.config import ExperimentConfig

# ── helpers ───────────────────────────────────────────────────────────────────


class DummyBinaryModel(nn.Module):
    """Minimal model that accepts (B, 3, 32, 32) and returns (B, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc(x.flatten(1)))


class FakeDataModule:
    """Provides tiny fake batches for trainer tests."""

    def __init__(self, n_batches: int = 2) -> None:
        self._n = n_batches

    def _batches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.randn(4, 3, 32, 32), torch.randint(0, 2, (4,)))
            for _ in range(self._n)
        ]

    def train_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._batches()

    def val_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._batches()


@pytest.fixture
def minimal_config(tmp_path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": "test_run",
            "task": "binary",
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {
                "learning_rate": 0.1,
                "epochs": 3,
                "batch_size": 4,
                "early_stopping_patience": 2,
                "seed": 0,
            },
            "data": {"base_dir": str(tmp_path)},
            "output": {
                "models_dir": str(tmp_path / "models"),
                "graphics_dir": str(tmp_path / "graphics"),
                "logs_dir": str(tmp_path / "logs"),
                "reports_dir": str(tmp_path / "reports"),
            },
        }
    )


# ── unit tests ────────────────────────────────────────────────────────────────


class TestSeedEverything:
    def test_does_not_raise(self) -> None:
        """_seed_everything() must complete without exceptions."""
        _seed_everything(42)
        _seed_everything(0)

    def test_reproducible_tensors(self) -> None:
        """Same seed must produce identical random tensors."""
        _seed_everything(7)
        a = torch.randn(10)
        _seed_everything(7)
        b = torch.randn(10)
        assert torch.allclose(a, b)

    def test_reproducible_numpy(self) -> None:
        """Same seed must produce identical numpy arrays."""
        import numpy as np

        _seed_everything(11)
        a = np.random.rand(10)
        _seed_everything(11)
        b = np.random.rand(10)
        assert np.allclose(a, b)

    def test_reproducible_python_random(self) -> None:
        """Same seed must produce identical Python random sequences."""
        import random as py_random

        _seed_everything(13)
        a = [py_random.random() for _ in range(10)]
        _seed_everything(13)
        b = [py_random.random() for _ in range(10)]
        assert a == b

    def test_default_enables_benchmark(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Default (non-deterministic) mode must enable cuDNN auto-tuning."""
        monkeypatch.setattr(cudnn, "deterministic", True)
        monkeypatch.setattr(cudnn, "benchmark", False)
        _seed_everything(0)
        assert cudnn.deterministic is False
        assert cudnn.benchmark is True

    def test_deterministic_disables_benchmark(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deterministic mode must disable cuDNN auto-tuning for reproducibility."""
        monkeypatch.setattr(cudnn, "deterministic", False)
        monkeypatch.setattr(cudnn, "benchmark", True)
        _seed_everything(0, deterministic=True)
        assert cudnn.deterministic is True
        assert cudnn.benchmark is False


class TestDataclasses:
    def test_epoch_result(self) -> None:
        """EpochResult must store all five fields including train_accuracy."""
        r = EpochResult(
            epoch=1,
            train_loss=0.5,
            train_accuracy=0.7,
            val_loss=0.4,
            val_accuracy=0.8,
        )
        assert r.epoch == 1
        assert r.train_loss == 0.5
        assert r.train_accuracy == 0.7

    def test_train_result(self) -> None:
        """TrainResult must track best_epoch, history, and device_used."""
        r = TrainResult(
            best_epoch=3, best_val_loss=0.2, total_epochs=5, device_used="cpu"
        )
        assert r.best_epoch == 3
        assert r.history == []
        assert r.device_used == "cpu"


class TestTrainerFit:
    def test_fit_completes(self, minimal_config: ExperimentConfig) -> None:
        """fit() must return a TrainResult without raising."""
        trainer = Trainer(minimal_config)
        result = trainer.fit(DummyBinaryModel(), FakeDataModule())
        assert isinstance(result, TrainResult)

    def test_run_json_written(self, minimal_config: ExperimentConfig) -> None:
        """fit() must write a run.json file with required keys."""
        trainer = Trainer(minimal_config)
        trainer.fit(DummyBinaryModel(), FakeDataModule())

        run_dirs = list(
            (minimal_config.output.models_dir / minimal_config.name).glob("*/run.json")
        )
        assert len(run_dirs) == 1

        data: dict[str, Any] = json.loads(run_dirs[0].read_text(encoding="utf-8"))
        assert "id" in data
        assert "experiment" in data
        assert "status" in data
        assert "metrics" in data
        assert "history" in data
        assert "artifacts" in data

    def test_model_checkpoint_saved(self, minimal_config: ExperimentConfig) -> None:
        """fit() must save best_model.pth."""
        trainer = Trainer(minimal_config)
        result = trainer.fit(DummyBinaryModel(), FakeDataModule())
        assert result.model_path.exists()

    def test_a_refused_checkpoint_is_sent_to_the_file_fit_saves(
        self, minimal_config: ExperimentConfig, tmp_path: Path
    ) -> None:
        result = Trainer(minimal_config).fit(DummyBinaryModel(), FakeDataModule())
        ckpt = tmp_path / "other.pth"
        torch.save({"other": torch.zeros(1)}, ckpt)

        with pytest.raises(ValueError, match=f" {re.escape(result.model_path.name)}, "):
            load_local_weights(DummyBinaryModel(), ckpt)

    def test_early_stopping_triggers(
        self, minimal_config: ExperimentConfig, tmp_path: Path
    ) -> None:
        """fit() must stop before max epochs when val_loss does not improve."""
        # patience=2, epochs=10 — early stopping should kick in well before epoch 10
        config = ExperimentConfig.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "epochs": 10,
                    "early_stopping_patience": 2,
                },
            }
        )
        trainer = Trainer(config)

        # bias is required so the optimizer doesn't get an empty parameter list;
        # the model returns a constant, so val_loss never improves.
        class ConstantModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(x.size(0), 1, device=x.device) + self.bias * 0

        result = trainer.fit(ConstantModel(), FakeDataModule())
        assert result.total_epochs < 10

    def test_history_entries_match_epochs_trained(
        self, minimal_config: ExperimentConfig
    ) -> None:
        """History list must have one entry per epoch actually trained."""
        trainer = Trainer(minimal_config)
        result = trainer.fit(DummyBinaryModel(), FakeDataModule())
        assert len(result.history) == result.total_epochs


class DummyMulticlassModel(nn.Module):
    """Minimal model that accepts (B, 3, 32, 32) and returns (B, 3)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc(x.flatten(1)))


class FakeMulticlassDataModule:
    """Provides tiny fake batches with 3 classes."""

    def _batches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.randn(6, 3, 32, 32), torch.randint(0, 3, (6,))) for _ in range(2)
        ]

    def train_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._batches()

    def val_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self._batches()


class TestTrainerMulticlass:
    @pytest.fixture
    def multiclass_config(self, tmp_path: Path) -> ExperimentConfig:
        return ExperimentConfig.model_validate(
            {
                "name": "mc_run",
                "task": "multiclass",
                "model": {"name": "resnet18", "num_classes": 3, "pretrained": False},
                "training": {
                    "learning_rate": 0.1,
                    "epochs": 2,
                    "batch_size": 4,
                    "early_stopping_patience": 5,
                    "seed": 0,
                },
                "data": {"base_dir": str(tmp_path)},
                "output": {
                    "models_dir": str(tmp_path / "models"),
                    "graphics_dir": str(tmp_path / "graphics"),
                    "logs_dir": str(tmp_path / "logs"),
                    "reports_dir": str(tmp_path / "reports"),
                },
            }
        )

    def test_multiclass_fit_completes(
        self, multiclass_config: ExperimentConfig
    ) -> None:
        """fit() with multiclass config must return a TrainResult."""
        trainer = Trainer(multiclass_config)
        result = trainer.fit(DummyMulticlassModel(), FakeMulticlassDataModule())
        assert isinstance(result, TrainResult)
        assert result.model_path.exists()


class TestSchedulerBuild:
    def test_none_returns_no_scheduler(self, minimal_config: ExperimentConfig) -> None:
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "scheduler": {"kind": "none"},
                },
            }
        )
        trainer = Trainer(cfg)
        optimizer = trainer._build_optimizer(DummyBinaryModel())
        assert trainer._build_scheduler(optimizer) is None

    def test_cosine_returns_cosine_annealing(
        self, minimal_config: ExperimentConfig
    ) -> None:
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "scheduler": {"kind": "cosine"},
                },
            }
        )
        trainer = Trainer(cfg)
        optimizer = trainer._build_optimizer(DummyBinaryModel())
        sched = trainer._build_scheduler(optimizer)
        assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_step_returns_step_lr(self, minimal_config: ExperimentConfig) -> None:
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "scheduler": {"kind": "step", "step_size": 5, "gamma": 0.5},
                },
            }
        )
        trainer = Trainer(cfg)
        optimizer = trainer._build_optimizer(DummyBinaryModel())
        sched = trainer._build_scheduler(optimizer)
        assert isinstance(sched, torch.optim.lr_scheduler.StepLR)

    def test_plateau_returns_reduce_on_plateau(
        self, minimal_config: ExperimentConfig
    ) -> None:
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "scheduler": {"kind": "plateau", "patience": 3, "factor": 0.3},
                },
            }
        )
        trainer = Trainer(cfg)
        optimizer = trainer._build_optimizer(DummyBinaryModel())
        sched = trainer._build_scheduler(optimizer)
        assert isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)


class TestSchedulerStepsDuringFit:
    def test_cosine_changes_lr_across_epochs(
        self, minimal_config: ExperimentConfig
    ) -> None:
        """Cosine scheduler must reduce LR over the course of training."""
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "epochs": 4,
                    "scheduler": {"kind": "cosine"},
                },
            }
        )
        trainer = Trainer(cfg)
        model = DummyBinaryModel()
        opt = trainer._build_optimizer(model)
        initial_lr = opt.param_groups[0]["lr"]
        trainer.fit(model, FakeDataModule(), optimizer=opt)
        final_lr = opt.param_groups[0]["lr"]
        assert final_lr < initial_lr


class TestMixedPrecision:
    def test_amp_silently_skipped_on_cpu(
        self, minimal_config: ExperimentConfig
    ) -> None:
        """mixed_precision=True must be a no-op when device is CPU."""
        from visionforge.utils.config import ExperimentConfig as EC

        cfg = EC.model_validate(
            {
                **minimal_config.model_dump(mode="json"),
                "training": {
                    **minimal_config.training.model_dump(mode="json"),
                    "mixed_precision": True,
                },
                "device": {"kind": "cpu"},
            }
        )
        trainer = Trainer(cfg)
        result = trainer.fit(DummyBinaryModel(), FakeDataModule())
        assert isinstance(result, TrainResult)


class TestTrainerOptimizers:
    @pytest.fixture
    def base_config(self, tmp_path: Path) -> dict[str, Any]:
        return {
            "name": "opt_run",
            "task": "binary",
            "model": {"name": "resnet18", "num_classes": 1, "pretrained": False},
            "training": {
                "learning_rate": 0.1,
                "epochs": 1,
                "batch_size": 4,
                "early_stopping_patience": 5,
                "seed": 0,
            },
            "data": {"base_dir": str(tmp_path)},
            "output": {
                "models_dir": str(tmp_path / "models"),
                "graphics_dir": str(tmp_path / "graphics"),
                "logs_dir": str(tmp_path / "logs"),
                "reports_dir": str(tmp_path / "reports"),
            },
        }

    @pytest.mark.parametrize("optimizer", ["adam", "sgd", "adamw"])
    def test_all_optimizers_complete(
        self, base_config: dict[str, Any], optimizer: str
    ) -> None:
        """fit() must complete with each supported optimizer."""
        base_config["training"]["optimizer"] = optimizer
        config = ExperimentConfig.model_validate(base_config)
        trainer = Trainer(config)
        result = trainer.fit(DummyBinaryModel(), FakeDataModule())
        assert isinstance(result, TrainResult)


class NaNBinaryModel(DummyBinaryModel):
    """Forward pass that only ever produces NaN."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * float("nan")


class TestNonFiniteValidationMetric:
    def test_fit_stops_in_epoch_one_and_says_why(
        self, minimal_config: ExperimentConfig
    ) -> None:
        """A NaN val_loss used to run every epoch, then fail on a missing checkpoint."""
        trainer = Trainer(minimal_config)
        model, data_module = NaNBinaryModel(), FakeDataModule()
        with pytest.raises(NonFiniteMetricError, match="non-finite") as caught:
            trainer.fit(model, data_module)
        assert "val_loss" in str(caught.value)
        assert "nan" in str(caught.value)
        assert caught.value.epoch == 1

        run_dir = next(
            (minimal_config.output.models_dir / minimal_config.name).iterdir()
        )
        assert not (run_dir / "best_model.pth").exists()
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert data["status"] == "failed"
        assert data["metrics"]["total_epochs"] == 1
        assert [w["code"] for w in data["warnings"]] == ["non_finite_metric"]

    def test_closes_tensorboard_even_when_writing_run_json_fails(
        self, minimal_config: ExperimentConfig, tmp_path: Path
    ) -> None:
        class FakeWriter:
            closed = False

            def close(self) -> None:
                self.closed = True

        not_a_dir = tmp_path / "file"
        not_a_dir.write_text("x", encoding="utf-8")
        writer = FakeWriter()
        state = EpochState[Any]([], float("inf"), 0, 0, 1)
        trainer = Trainer(minimal_config)
        error = NonFiniteMetricError("val_loss", 1, float("nan"))
        with pytest.raises(OSError):
            trainer._record_failure(
                error,
                state,
                not_a_dir,
                not_a_dir / "best_model.pth",
                None,
                writer,  # type: ignore[arg-type]
            )
        assert writer.closed
