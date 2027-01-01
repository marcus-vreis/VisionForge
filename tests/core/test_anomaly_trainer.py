from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from visionforge.core import resume, training_loop
from visionforge.core.anomaly_trainer import (
    AnomalyTrainer,
    AnomalyTrainResult,
    compute_auroc,
    compute_threshold,
)
from visionforge.core.cancellation import CancellationToken
from visionforge.core.training_loop import NonFiniteMetricError
from visionforge.models.anomaly_factory import ConvAutoencoder, PatchCore
from visionforge.utils.anomaly_config import AnomalyConfig


class FakeAnomalyDataModule:
    """Fixed (image, label) batches; train is normal-only, test is mixed."""

    def __init__(self, size: int = 16, n_batches: int = 2) -> None:
        self._s = size
        self._n = n_batches

    def train_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.randn(2, 3, self._s, self._s), torch.zeros(2, dtype=torch.long))
            for _ in range(self._n)
        ]

    def test_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.randn(2, 3, self._s, self._s), torch.tensor([0, 1]))
            for _ in range(self._n)
        ]


def _config(tmp_path: Path, overrides: dict | None = None) -> AnomalyConfig:
    raw: dict = {
        "name": "anom_run",
        "model": {"name": "autoencoder", "latent_dim": 8},
        "data": {"base_dir": str(tmp_path), "image_size": 32},
        "training": {
            "learning_rate": 0.01,
            "epochs": 2,
            "batch_size": 2,
            "early_stopping_patience": 2,
            "seed": 0,
        },
        "output": {"models_dir": str(tmp_path / "models")},
        "device": {"kind": "cpu"},
    }
    if overrides:
        for key, val in overrides.items():
            raw.setdefault(key, {})
            if isinstance(val, dict):
                raw[key].update(val)
            else:
                raw[key] = val
    return AnomalyConfig.model_validate(raw)


# ── metric helpers ────────────────────────────────────────────────────────────


class TestMetricHelpers:
    def test_auroc_perfect_separation(self) -> None:
        scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
        labels = torch.tensor([0, 0, 1, 1])
        assert compute_auroc(scores, labels) == 1.0

    def test_auroc_reversed(self) -> None:
        scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
        labels = torch.tensor([0, 0, 1, 1])
        assert compute_auroc(scores, labels) == 0.0

    def test_auroc_single_class_is_undefined(self) -> None:
        # Was 0.5, a chance-level number for a quantity never measured (#170).
        scores = torch.tensor([0.3, 0.6])
        labels = torch.tensor([0, 0])
        assert compute_auroc(scores, labels) is None

    def test_threshold_percentile(self) -> None:
        normal = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        # 100th percentile is the max
        assert compute_threshold(normal, 100.0) == 4.0
        # 0th percentile is the min
        assert compute_threshold(normal, 0.0) == 0.0


# ── fit ───────────────────────────────────────────────────────────────────────


class TestFitAutoencoder:
    def test_runs_and_writes_run_json(self, tmp_path: Path) -> None:
        trainer = AnomalyTrainer(_config(tmp_path))
        result = trainer.fit(ConvAutoencoder(latent_dim=8), FakeAnomalyDataModule())
        assert result.model_path.is_file()
        run_json = json.loads(
            (result.model_path.parent / "run.json").read_text(encoding="utf-8")
        )
        assert run_json["status"] == "completed"
        for key in ("auroc", "threshold", "image_f1", "best_epoch"):
            assert key in run_json["metrics"]
        assert "torch" in run_json["environment"]

    def test_emits_sse_events(self, tmp_path: Path) -> None:
        events: list[dict] = []
        trainer = AnomalyTrainer(_config(tmp_path))
        trainer.fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(),
            progress_callback=events.append,
        )
        kinds = [e["event"] for e in events]
        assert kinds[0] == "start"
        assert kinds[-1] == "end"
        epoch_ev = next(e for e in events if e["event"] == "epoch_end")
        assert "test_auroc" in epoch_ev
        assert epoch_ev["lr"] == pytest.approx(0.01)

    def test_history_names_the_auroc_for_its_split(self, tmp_path: Path) -> None:
        """The per-epoch AUROC is scored on the test split: ``test_auroc`` (ADR-241)."""
        trainer = AnomalyTrainer(_config(tmp_path))
        result = trainer.fit(ConvAutoencoder(latent_dim=8), FakeAnomalyDataModule())
        run_json = json.loads(
            (result.model_path.parent / "run.json").read_text(encoding="utf-8")
        )

        assert [sorted(row) for row in run_json["history"]] == [
            ["epoch", "test_auroc", "train_loss", "val_image_f1", "val_threshold"]
        ] * result.total_epochs

    def test_the_epoch_event_carries_the_same_names_as_the_history(
        self, tmp_path: Path
    ) -> None:
        events: list[dict[str, object]] = []
        trainer = AnomalyTrainer(_config(tmp_path))
        result = trainer.fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(),
            progress_callback=events.append,
        )
        streamed = [e["test_auroc"] for e in events if e["event"] == "epoch_end"]

        assert streamed == [h.test_auroc for h in result.history]

    def test_a_slow_epoch_streams_its_batches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Interval 0 stands for an epoch slower than the reporting interval."""
        monkeypatch.setattr(training_loop, "BATCH_PROGRESS_INTERVAL_S", 0.0)
        events: list[dict] = []
        AnomalyTrainer(_config(tmp_path)).fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(n_batches=3),
            progress_callback=events.append,
        )
        batches = [(e["epoch"], e["batch"]) for e in events if e["event"] == "batch"]
        epochs = sorted({e["epoch"] for e in events if e["event"] == "epoch_end"})
        # Every batch of every epoch, the last one included (ADR-205).
        assert batches == [(ep, b) for ep in epochs for b in (1, 2, 3)]


class TestAutoencoderScheduler:
    """ADR-038: the task takes ``training.scheduler``, so the loop applies it."""

    @staticmethod
    def _config(tmp_path: Path, scheduler: dict, epochs: int = 3) -> AnomalyConfig:
        return _config(
            tmp_path,
            {
                "training": {
                    "epochs": epochs,
                    "early_stopping_patience": 0,
                    "scheduler": scheduler,
                }
            },
        )

    @staticmethod
    def _rates(events: list[dict]) -> list[float]:
        return [e["lr"] for e in events if e["event"] == "epoch_end"]

    def test_the_rate_follows_the_configured_scheduler(self, tmp_path: Path) -> None:
        cfg = self._config(tmp_path, {"kind": "step", "step_size": 1, "gamma": 0.1})
        events: list[dict] = []
        AnomalyTrainer(cfg).fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(),
            progress_callback=events.append,
        )
        assert self._rates(events) == pytest.approx([1e-2, 1e-3, 1e-4])

    def test_plateau_watches_the_training_loss(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The task has no validation split; the same loss picks the checkpoint."""
        cfg = self._config(tmp_path, {"kind": "plateau", "patience": 1, "factor": 0.5})
        losses = iter([1.0, 2.0, 2.0])
        monkeypatch.setattr(
            AnomalyTrainer, "_train_autoencoder_epoch", lambda *_: next(losses)
        )
        seen: list[float] = []
        real = training_loop.step_scheduler

        def spy(scheduler: object, loss: float) -> None:
            seen.append(loss)
            real(scheduler, loss)

        monkeypatch.setattr(training_loop, "step_scheduler", spy)
        AnomalyTrainer(cfg).fit(ConvAutoencoder(latent_dim=8), FakeAnomalyDataModule())
        assert seen == [1.0, 2.0, 2.0]

    @pytest.mark.parametrize("older", [False, True])
    def test_a_continued_run_keeps_its_schedule(
        self, tmp_path: Path, older: bool
    ) -> None:
        cfg = self._config(tmp_path, {"kind": "step", "step_size": 1, "gamma": 0.1})
        token = CancellationToken()
        stopped = AnomalyTrainer(cfg).fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(),
            progress_callback=lambda e: (
                token.cancel() if e["event"] == "epoch_end" else None
            ),
            cancel_token=token,
        )
        run_dir = stopped.model_path.parent
        if older:
            # Written before the scheduler was applied: the whole run had one rate.
            state = resume.require_resume_state(run_dir)
            state.scheduler = None
            state.optimizer["param_groups"][0]["lr"] = 1e-2
            resume.save_resume_state(run_dir, state)

        events: list[dict] = []
        AnomalyTrainer(cfg).fit(
            ConvAutoencoder(latent_dim=8),
            FakeAnomalyDataModule(),
            progress_callback=events.append,
            resume_dir=run_dir,
        )
        expected = [1e-2, 1e-2] if older else [1e-3, 1e-4]
        assert self._rates(events) == pytest.approx(expected)


class NaNAutoencoder(ConvAutoencoder):
    """Reconstruction that only ever produces NaN."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * float("nan")


class TestAutoencoderNonFinite:
    def test_nan_loss_stops_in_epoch_one_and_marks_the_run_failed(
        self, tmp_path: Path
    ) -> None:
        """A NaN train_loss never beat best_loss: it ran every epoch, saved nothing."""
        config = _config(tmp_path)
        trainer = AnomalyTrainer(config)
        model, data_module = NaNAutoencoder(latent_dim=8), FakeAnomalyDataModule()
        with pytest.raises(NonFiniteMetricError, match="non-finite") as caught:
            trainer.fit(model, data_module)
        assert "train_loss" in str(caught.value)
        assert caught.value.epoch == 1

        run_dir = next((config.output.models_dir / config.name).iterdir())
        assert not (run_dir / "best_model.pth").exists()
        data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert data["status"] == "failed"
        assert "non-finite" in data["error"]
        assert [w["code"] for w in data["warnings"]] == ["non_finite_metric"]


class TestFitPatchCore:
    def test_patchcore_fit_runs(self, tmp_path: Path) -> None:
        cfg = _config(
            tmp_path,
            {
                "model": {
                    "name": "patchcore",
                    "backbone": "resnet18",
                    "pretrained": False,
                    "coreset_ratio": 0.5,
                },
                "data": {"base_dir": str(tmp_path), "image_size": 64},
            },
        )
        trainer = AnomalyTrainer(cfg)
        model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.5)
        result = trainer.fit(model, FakeAnomalyDataModule(size=64))
        assert result.model_path.is_file()
        assert result.total_epochs == 1  # single fit pass

    def test_patchcore_streams_its_phases(self, tmp_path: Path) -> None:
        """PatchCore has no epochs, and building the bank can take an hour.

        Before this, the single `epoch_end` at the very end was the only output,
        so the overlay sat at 0% for the whole run — indistinguishable from a
        hung process. Each phase now reports, and the phases must arrive in
        order, complete, and before the epoch that closes the run.
        """
        cfg = _config(
            tmp_path,
            {
                "model": {
                    "name": "patchcore",
                    "backbone": "resnet18",
                    "pretrained": False,
                    "coreset_ratio": 0.5,
                },
                "data": {"base_dir": str(tmp_path), "image_size": 64},
            },
        )
        events: list[dict[str, object]] = []
        trainer = AnomalyTrainer(cfg)
        model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.5)

        trainer.fit(
            model,
            FakeAnomalyDataModule(size=64),
            progress_callback=events.append,
        )

        phases = [e for e in events if e["event"] == "phase"]
        assert phases, "the run reported no phase at all"
        labels = list(dict.fromkeys(str(e["label"]) for e in phases))
        assert labels == ["extraindo features", "montando o banco", "pontuando"]
        # Every phase ends complete, and nothing reports past its own total.
        for label in labels:
            of_label = [e for e in phases if e["label"] == label]
            assert of_label[-1]["done"] == of_label[-1]["total"], label
            assert all(int(str(e["done"])) <= int(str(e["total"])) for e in of_label)
        # The closing epoch_end comes after the work, not instead of it.
        assert events.index(phases[-1]) < events.index(
            next(e for e in events if e["event"] == "epoch_end")
        )

    def test_patchcore_has_no_train_loss_instead_of_a_zero(
        self, tmp_path: Path
    ) -> None:
        """PatchCore trains nothing by gradient: a 0.0 loss is a measurement it
        never made, and it drew a flat line at zero on the loss chart."""
        cfg = _config(
            tmp_path,
            {
                "model": {
                    "name": "patchcore",
                    "backbone": "resnet18",
                    "pretrained": False,
                    "coreset_ratio": 0.5,
                },
                "data": {"base_dir": str(tmp_path), "image_size": 64},
            },
        )
        events: list[dict[str, object]] = []
        trainer = AnomalyTrainer(cfg)
        model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.5)

        result = trainer.fit(
            model,
            FakeAnomalyDataModule(size=64),
            progress_callback=events.append,
        )

        epoch_ev = next(e for e in events if e["event"] == "epoch_end")
        assert epoch_ev["train_loss"] is None
        assert result.history[0].train_loss is None

    def test_evaluate_returns_metrics(self, tmp_path: Path) -> None:
        trainer = AnomalyTrainer(_config(tmp_path))
        dm = FakeAnomalyDataModule()
        model = ConvAutoencoder(latent_dim=8)
        auroc, threshold, f1 = trainer.evaluate(
            model, dm.train_loader(), dm.test_loader()
        )
        # Both classes are in the test split, so both metrics are defined.
        assert auroc is not None
        assert f1 is not None
        assert 0.0 <= auroc <= 1.0
        assert 0.0 <= f1 <= 1.0
        assert isinstance(threshold, float)


class TestPatchCoreStops:
    """PatchCore has no epochs, so a stop lands between its phases (ADR-111)."""

    @staticmethod
    def _fit(
        tmp_path: Path, stop_on_label: str
    ) -> tuple[AnomalyTrainResult, list[dict]]:
        cfg = _config(
            tmp_path,
            {
                "model": {
                    "name": "patchcore",
                    "backbone": "resnet18",
                    "pretrained": False,
                    "coreset_ratio": 0.5,
                },
                "data": {"base_dir": str(tmp_path), "image_size": 64},
            },
        )
        token = CancellationToken()
        events: list[dict] = []

        def press_stop(event: dict) -> None:
            events.append(event)
            if event.get("label") == stop_on_label and event.get("done") == 1:
                token.cancel()

        model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.5)
        result = AnomalyTrainer(cfg).fit(
            model,
            FakeAnomalyDataModule(size=64, n_batches=3),
            progress_callback=press_stop,
            cancel_token=token,
        )
        return result, events

    def test_a_stop_during_extraction_keeps_no_bank(self, tmp_path: Path) -> None:
        result, events = self._fit(tmp_path, "extraindo features")

        extracted = [
            e["done"] for e in events if e.get("label") == "extraindo features"
        ]
        assert extracted == [0, 1]  # stopped after the first of three batches
        assert not any(e.get("label") == "montando o banco" for e in events)
        # A bank from a third of the normals would be another model; none is kept.
        assert result.total_epochs == 0
        assert result.best_auroc is None
        assert result.stopped is True
        assert not result.model_path.exists()
        assert events[-1]["event"] == "end"

    def test_a_stop_during_the_bank_keeps_it_unscored(self, tmp_path: Path) -> None:
        result, events = self._fit(tmp_path, "montando o banco")

        # The bank is one call: it finishes, is saved, and scoring is skipped.
        assert any(e.get("label") == "montando o banco" for e in events)
        assert not any(e.get("label") == "pontuando" for e in events)
        assert result.model_path.is_file()
        assert result.total_epochs == 1
        assert result.history == []
        assert result.best_auroc is None
        assert result.stopped is True  # the scoring it skipped is the cut
        run_json = json.loads(
            (result.model_path.parent / "run.json").read_text("utf-8")
        )
        assert run_json["metrics"]["auroc"] is None
        assert run_json["metrics"]["total_epochs"] == 1

    def test_a_stop_during_scoring_lets_the_fit_finish(self, tmp_path: Path) -> None:
        """Scoring is the last phase: nothing is left to skip, so it is not cut."""
        result, events = self._fit(tmp_path, "pontuando")

        assert [e["done"] for e in events if e.get("label") == "pontuando"] == [
            0,
            1,
            2,
        ]
        assert result.stopped is False
        assert result.best_auroc is not None


class TestTensorBoardTracking:
    def _install_fake_writer(self, monkeypatch, calls):  # type: ignore[no-untyped-def]
        import sys
        import types

        class FakeWriter:
            def __init__(self, log_dir: str) -> None:
                self.log_dir = log_dir

            def add_scalar(self, tag: str, value: float, step: int) -> None:
                calls.append((tag, value, step))

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        fake_mod = types.ModuleType("torch.utils.tensorboard")
        fake_mod.SummaryWriter = FakeWriter  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_mod)

    def test_autoencoder_logs_per_epoch_scalars(
        self, monkeypatch, tmp_path: Path
    ) -> None:  # type: ignore[no-untyped-def]
        calls: list[tuple[str, float, int]] = []
        self._install_fake_writer(monkeypatch, calls)

        trainer = AnomalyTrainer(_config(tmp_path))
        trainer.fit(ConvAutoencoder(latent_dim=8), FakeAnomalyDataModule())

        tags = {tag for tag, _, _ in calls}
        assert {"loss/recon_train", "auroc/test", "image_f1/val"} <= tags
        # one entry per epoch for the recon loss (2 epochs configured)
        recon_steps = [step for tag, _, step in calls if tag == "loss/recon_train"]
        assert recon_steps == [1, 2]

    def test_patchcore_logs_single_step(self, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
        calls: list[tuple[str, float, int]] = []
        self._install_fake_writer(monkeypatch, calls)

        cfg = _config(
            tmp_path,
            {"model": {"name": "patchcore", "backbone": "resnet18"}},
        )
        model = PatchCore(backbone="resnet18", pretrained=False)
        AnomalyTrainer(cfg).fit(model, FakeAnomalyDataModule(size=64))

        assert "auroc/test" in {t for t, _, _ in calls}
        assert all(step == 1 for _, _, step in calls)


class _NormalOnlyTestSplit(FakeAnomalyDataModule):
    """A test/ folder with only normal images: AUROC has nothing to rank."""

    def test_loader(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.randn(2, 3, self._s, self._s), torch.zeros(2, dtype=torch.long))
            for _ in range(self._n)
        ]


def _patchcore_config(tmp_path: Path) -> AnomalyConfig:
    return _config(
        tmp_path,
        {
            "model": {
                "name": "patchcore",
                "backbone": "resnet18",
                "pretrained": False,
                "coreset_ratio": 0.5,
            },
            "data": {"base_dir": str(tmp_path), "image_size": 32},
        },
    )


class TestSingleClassTestSplit:
    """AUROC on a one-class test split is undefined, not 0.5 (#170)."""

    def test_auroc_is_none_with_one_class(self) -> None:
        assert compute_auroc(torch.rand(5), torch.zeros(5)) is None

    def test_auroc_is_none_with_only_anomalies(self) -> None:
        assert compute_auroc(torch.rand(4), torch.ones(4)) is None

    def test_auroc_still_measured_with_both_classes(self) -> None:
        scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
        labels = torch.tensor([0, 0, 1, 1])
        assert compute_auroc(scores, labels) == pytest.approx(1.0)

    def test_patchcore_records_null_instead_of_chance(self, tmp_path: Path) -> None:
        trainer = AnomalyTrainer(_patchcore_config(tmp_path))
        model = PatchCore(backbone="resnet18", pretrained=False, coreset_ratio=0.5)

        result = trainer.fit(model, _NormalOnlyTestSplit(size=32))

        assert result.best_auroc is None
        assert result.history[0].test_auroc is None
        assert result.history[0].val_image_f1 is None
        data = json.loads(
            (result.model_path.parent / "run.json").read_text(encoding="utf-8")
        )
        assert data["metrics"]["best_auroc"] is None
        assert data["history"][0]["test_auroc"] is None

    def test_autoencoder_epochs_log_without_a_number(self, tmp_path: Path) -> None:
        trainer = AnomalyTrainer(_config(tmp_path))
        events: list[dict[str, object]] = []

        result = trainer.fit(
            ConvAutoencoder(latent_dim=8),
            _NormalOnlyTestSplit(size=32),
            progress_callback=events.append,
        )

        assert [h.test_auroc for h in result.history] == [None] * result.total_epochs
        epochs = [e for e in events if e["event"] == "epoch_end"]
        assert epochs
        assert all(e["test_auroc"] is None for e in epochs)
