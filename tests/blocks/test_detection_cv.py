"""Detection K-fold (ADR-270): fold trees, scoring, failures, and a real run.

Most tests hand the K-fold a trainer that reads the fold's tree from disk and
returns a recorded history, so they check what each fold sees and how it is
scored without training. One test trains the torchvision detector for real on
CPU, two folds of one epoch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from visionforge.blocks.detection_cv import (
    FOLD_DATA_DIR,
    run_detection_cross_validation,
)
from visionforge.core.cancellation import CancellationToken
from visionforge.core.run_groups import finish_kfold
from visionforge.utils.detection_config import DetectionConfig, check_detection_kfold
from visionforge.utils.messages import message, using_lang

_N_TRAIN = 6


def _make_dataset(base: Path, n_train: int = _N_TRAIN, *, classes: int = 1) -> Path:
    """A YOLO tree: ``n_train`` train images, 2 val images, one box each."""
    for split, count in (("train", n_train), ("val", 2)):
        images = base / "images" / split
        labels = base / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            Image.new("RGB", (64, 64), (40 + i * 20, 90, 120)).save(
                images / f"{split}{i}.png"
            )
            (labels / f"{split}{i}.txt").write_text(
                f"{i % classes} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
            )
    return base


def _config(
    tmp_path: Path,
    base: Path | None = None,
    *,
    backend: str = "ultralytics",
    **training: Any,
) -> DetectionConfig:
    model: dict[str, Any] = (
        {
            "backend": "torchvision",
            "name": "fasterrcnn_mobilenet_v3_large_fpn",
            "num_classes": 1,
            "pretrained": False,
        }
        if backend == "torchvision"
        else {"backend": "ultralytics", "name": "yolo11n", "pretrained": False}
    )
    return DetectionConfig.model_validate(
        {
            "name": "det_cv",
            "model": model,
            "data": {
                "base_dir": str(base or _make_dataset(tmp_path / "ds")),
                "image_size": 64,
            },
            "training": {
                "epochs": 2,
                "batch_size": 2,
                "learning_rate": 0.005,
                "workers": 0,
                **training,
            },
            "output": {"models_dir": str(tmp_path / "models")},
            "device": {"kind": "cpu"},
        }
    )


@dataclass
class _Epoch:
    epoch: int
    map50: float | None
    map50_95: float | None
    precision: float | None = None
    recall: float | None = None


@dataclass
class _Result:
    best_epoch: int
    total_epochs: int
    history: list[_Epoch]
    run_dir: Path
    stopped: bool = False


@dataclass
class _Seen:
    """What one fold's trainer found on disk when it started."""

    name: str
    base_dir: Path
    data_yaml: Path | None
    train: set[str]
    val: set[str]
    labels: set[str]
    names_file: bool


@dataclass
class _Recorder:
    """A trainer factory that trains nothing and records each fold's tree."""

    history: list[_Epoch] = field(
        default_factory=lambda: [
            _Epoch(1, 0.4, 0.2, 0.5, 0.6),
            _Epoch(2, 0.3, 0.1, 0.45, 0.55),
        ]
    )
    best_epoch: int = 1
    stopped: bool = False
    fail_folds: frozenset[int] = frozenset()
    cancel_after: CancellationToken | None = None
    seen: list[_Seen] = field(default_factory=list)

    def __call__(self, config: DetectionConfig) -> _Recorder:
        self._config = config
        return self

    def fit(
        self,
        progress_callback: Any = None,
        cancel_token: CancellationToken | None = None,
    ) -> _Result:
        config = self._config
        base = config.data.base_dir
        assert base is not None
        self.seen.append(
            _Seen(
                name=config.name,
                base_dir=base,
                data_yaml=config.data.data_yaml,
                train={p.name for p in (base / "images" / "train").iterdir()},
                val={p.name for p in (base / "images" / "val").iterdir()},
                labels={
                    p.name for p in (base / "labels").rglob("*.txt") if p.is_file()
                },
                names_file=(base / "classes.txt").is_file(),
            )
        )
        if self.cancel_after is not None:
            self.cancel_after.cancel()
        fold = len(self.seen) - 1
        if fold in self.fail_folds:
            raise RuntimeError(f"fold {fold} broke")
        run_dir = config.output.models_dir / config.name / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        return _Result(
            best_epoch=self.best_epoch,
            total_epochs=len(self.history),
            history=list(self.history),
            run_dir=run_dir,
            stopped=self.stopped,
        )


def _train_names(base: Path) -> set[str]:
    return {p.name for p in (base / "images" / "train").iterdir()}


class TestFoldTrees:
    def test_each_fold_trains_on_the_rest_and_validates_on_its_part(
        self, tmp_path: Path
    ) -> None:
        base = _make_dataset(tmp_path / "ds")
        (base / "classes.txt").write_text("box\n", encoding="utf-8")
        recorder = _Recorder()
        report = run_detection_cross_validation(
            _config(tmp_path, base), n_folds=3, seed=0, trainer_factory=recorder
        )

        everything = _train_names(base)
        assert [s.name for s in recorder.seen] == [f"det_cv_fold{i}" for i in range(3)]
        vals = [s.val for s in recorder.seen]
        # The held-out parts partition the train images; nothing leaks.
        assert set().union(*vals) == everything
        assert sum(len(v) for v in vals) == _N_TRAIN
        for seen in recorder.seen:
            assert seen.train | seen.val == everything
            assert not seen.train & seen.val
            # Every image brought its label, and the val split of the dataset
            # is not used.
            assert seen.labels == {Path(n).with_suffix(".txt").name for n in everything}
            assert seen.data_yaml is None
            assert seen.names_file
            assert seen.base_dir.parent == (tmp_path / "models" / FOLD_DATA_DIR)
        assert [(f.train_size, f.val_size) for f in report.folds] == [(4, 2)] * 3
        # Each tree is removed when its fold ends, and the root once all did.
        assert not (tmp_path / "models" / FOLD_DATA_DIR).exists()
        # The dataset itself is untouched.
        assert sorted(p.name for p in base.iterdir()) == [
            "classes.txt",
            "images",
            "labels",
        ]

    def test_the_partition_follows_the_seed(self, tmp_path: Path) -> None:
        base = _make_dataset(tmp_path / "ds", n_train=10)

        def partition(seed: int, shuffle: bool = True) -> list[set[str]]:
            recorder = _Recorder()
            run_detection_cross_validation(
                _config(tmp_path, base),
                n_folds=2,
                seed=seed,
                shuffle=shuffle,
                trainer_factory=recorder,
            )
            return [s.val for s in recorder.seen]

        first = partition(3)
        again = partition(3)
        assert first == again
        assert first != partition(4)
        # Unshuffled, the folds are consecutive runs of the sorted paths.
        assert partition(0, shuffle=False)[0] == {f"train{i}.png" for i in range(5)}

    def test_images_in_subfolders_and_without_labels_are_kept(
        self, tmp_path: Path
    ) -> None:
        base = _make_dataset(tmp_path / "ds", n_train=2)
        nested = base / "images" / "train" / "cam2"
        nested.mkdir()
        Image.new("RGB", (64, 64)).save(nested / "deep.png")
        (base / "labels" / "train" / "cam2").mkdir()
        (base / "labels" / "train" / "cam2" / "deep.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
        # A background image: no label file.
        Image.new("RGB", (64, 64)).save(base / "images" / "train" / "empty.png")
        recorder = _Recorder()

        report = run_detection_cross_validation(
            _config(tmp_path, base),
            n_folds=2,
            shuffle=False,
            trainer_factory=recorder,
        )

        assert sum(f.val_size for f in report.folds) == 4
        labels = set().union(*(s.labels for s in recorder.seen))
        assert labels == {"train0.txt", "train1.txt", "deep.txt"}
        trees = set().union(*(s.train | s.val for s in recorder.seen))
        assert {"cam2", "empty.png", "train0.png", "train1.png"} <= trees


class TestScoring:
    def test_best_scores_the_best_epoch_row(self, tmp_path: Path) -> None:
        report = run_detection_cross_validation(
            _config(tmp_path), n_folds=2, trainer_factory=_Recorder()
        )

        assert report.metric == "map50_95"
        assert report.select_on == "best"
        for fold in report.folds:
            assert fold.status == "success"
            assert fold.selected_epoch == 1
            assert fold.metrics == {
                "map50_95": 0.2,
                "map50": 0.4,
                "precision": 0.5,
                "recall": 0.6,
            }
            assert fold.run_dir is not None
        assert report.aggregate["map50_95"]["mean"] == pytest.approx(0.2)
        assert report.aggregate["map50_95"]["n"] == 2
        assert set(report.aggregate) == {"map50_95", "map50", "precision", "recall"}

    def test_last_scores_the_final_epoch_row(self, tmp_path: Path) -> None:
        report = run_detection_cross_validation(
            _config(tmp_path, patience=0),
            n_folds=2,
            select_on="last",
            trainer_factory=_Recorder(),
        )

        assert report.select_on == "last"
        assert {f.selected_epoch for f in report.folds} == {2}
        assert report.aggregate["map50"]["mean"] == pytest.approx(0.3)

    @pytest.mark.parametrize(("shuffle", "seed"), [(True, 7), (False, 42)])
    def test_the_report_records_how_the_folds_were_drawn(
        self, tmp_path: Path, shuffle: bool, seed: int
    ) -> None:
        # The group copies them, and `visionforge reproduce` redraws the
        # same folds from them (ADR-268).
        report = run_detection_cross_validation(
            _config(tmp_path),
            n_folds=2,
            shuffle=shuffle,
            seed=seed,
            trainer_factory=_Recorder(),
        )

        assert (report.shuffle, report.fold_seed) == (shuffle, seed)

    def test_the_group_records_the_images_of_each_fold(self, tmp_path: Path) -> None:
        # Seven images in three folds: 3, 2 and 2 held out (ADR-287).
        base = _make_dataset(tmp_path / "ds", n_train=7)
        config = _config(tmp_path, base)
        cv = run_detection_cross_validation(
            config, n_folds=3, trainer_factory=_Recorder()
        )
        raw = config.model_dump(mode="json")
        raw["output"]["reports_dir"] = str(tmp_path / "reports")
        finish_kfold(
            cv,
            n_folds=3,
            config=raw,
            validated_config=raw,
            run_id="det_cv_1",
            token=None,
            models_dir=tmp_path / "models",
        )

        path = tmp_path / "models" / "det_cv_cv" / "det_cv_1" / "run.json"
        children = json.loads(path.read_text(encoding="utf-8"))["group"]["children"]
        assert [(c["train_size"], c["val_size"]) for c in children] == [
            (4, 3),
            (5, 2),
            (5, 2),
        ]

    def test_torchvision_ranks_on_map50_and_reports_only_what_it_measures(
        self, tmp_path: Path
    ) -> None:
        recorder = _Recorder(history=[_Epoch(1, 0.25, None)], best_epoch=1)
        report = run_detection_cross_validation(
            _config(tmp_path, backend="torchvision"),
            n_folds=2,
            trainer_factory=recorder,
        )

        assert report.metric == "map50"
        assert set(report.aggregate) == {"map50"}
        assert all(f.metrics == {"map50": 0.25} for f in report.folds)

    def test_a_fold_without_a_scored_epoch_fails(self, tmp_path: Path) -> None:
        recorder = _Recorder(history=[_Epoch(1, None, None)], best_epoch=0)
        report = run_detection_cross_validation(
            _config(tmp_path), n_folds=2, trainer_factory=recorder
        )

        assert {f.status for f in report.folds} == {"failed"}
        assert all("No epoch" in f.error for f in report.folds)
        assert report.aggregate == {}


class TestFailuresAndStops:
    def test_a_failed_fold_is_recorded_and_the_rest_run(self, tmp_path: Path) -> None:
        recorder = _Recorder(fail_folds=frozenset({1}))
        report = run_detection_cross_validation(
            _config(tmp_path), n_folds=3, trainer_factory=recorder
        )

        assert [f.status for f in report.folds] == ["success", "failed", "success"]
        assert report.folds[1].error == "fold 1 broke"
        assert report.folds[1].run_dir is None
        assert report.aggregate["map50_95"]["n"] == 2
        assert not (tmp_path / "models" / FOLD_DATA_DIR).exists()

    def test_a_fold_the_stop_cut_is_stopped_and_the_kfold_ends(
        self, tmp_path: Path
    ) -> None:
        token = CancellationToken()
        recorder = _Recorder(stopped=True, cancel_after=token)
        events: list[dict[str, Any]] = []
        report = run_detection_cross_validation(
            _config(tmp_path),
            n_folds=3,
            trainer_factory=recorder,
            cancel_token=token,
            progress_callback=events.append,
        )

        assert len(report.folds) == 1
        assert report.folds[0].status == "stopped"
        assert report.aggregate == {}
        assert [e["event"] for e in events] == ["trial_start"]

    def test_a_fold_that_failed_before_training_closes_its_progress(
        self, tmp_path: Path
    ) -> None:
        events: list[dict[str, Any]] = []
        run_detection_cross_validation(
            _config(tmp_path),
            n_folds=2,
            trainer_factory=_Recorder(fail_folds=frozenset({0, 1})),
            progress_callback=events.append,
        )

        ends = [e for e in events if e["event"] == "trial_end"]
        assert [(e["trial_index"], e["status"]) for e in ends] == [
            (0, "failed"),
            (1, "failed"),
        ]


class TestRefusals:
    def test_fewer_than_two_folds(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        recorder = _Recorder()
        with pytest.raises(ValueError, match="n_folds must be >= 2"):
            run_detection_cross_validation(config, n_folds=1, trainer_factory=recorder)

    def test_more_folds_than_train_images(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        recorder = _Recorder()
        with pytest.raises(ValueError, match=r"cannot exceed the number of train"):
            run_detection_cross_validation(
                config, n_folds=_N_TRAIN + 1, trainer_factory=recorder
            )
        assert recorder.seen == []

    def test_a_config_that_reads_its_splits_from_data_yaml(
        self, tmp_path: Path
    ) -> None:
        config = _config(tmp_path)
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text("train: images/train\n", encoding="utf-8")
        config = config.model_copy(
            update={"data": config.data.model_copy(update={"data_yaml": data_yaml})}
        )
        recorder = _Recorder()
        with using_lang("en"), pytest.raises(ValueError) as info:
            run_detection_cross_validation(config, n_folds=2, trainer_factory=recorder)
        assert str(info.value) == message("en", "cv.detection_needs_base_dir")
        assert recorder.seen == []

    def test_last_under_ultralytics_early_stopping(self, tmp_path: Path) -> None:
        config = _config(tmp_path, patience=5)
        recorder = _Recorder()
        with using_lang("en"), pytest.raises(ValueError) as info:
            run_detection_cross_validation(
                config, n_folds=2, select_on="last", trainer_factory=recorder
            )
        assert str(info.value) == message(
            "en", "cv.detection_last_patience", patience=5
        )

    def test_last_is_accepted_where_no_early_stopping_reads_the_fold(
        self, tmp_path: Path
    ) -> None:
        # patience 0 turns Ultralytics' early stopping off; the torchvision
        # loop has none, so its patience is not read.
        check_detection_kfold(_config(tmp_path, patience=0), "last")
        check_detection_kfold(
            _config(tmp_path, backend="torchvision", patience=5), "last"
        )
        check_detection_kfold(_config(tmp_path, patience=5), "best")


def test_two_folds_train_a_real_detector_end_to_end(tmp_path: Path) -> None:
    """The torchvision detector, random init, one epoch per fold on CPU."""
    base = _make_dataset(tmp_path / "ds", n_train=4)
    config = _config(tmp_path, base, backend="torchvision", epochs=1)
    events: list[dict[str, Any]] = []

    report = run_detection_cross_validation(
        config, n_folds=2, seed=0, progress_callback=events.append
    )

    assert [f.status for f in report.folds] == ["success", "success"], [
        f.error for f in report.folds
    ]
    assert report.metric == "map50"
    assert report.aggregate["map50"]["n"] == 2
    for fold in report.folds:
        assert fold.train_size == 2
        assert fold.val_size == 2
        assert fold.selected_epoch == 1
        assert fold.run_dir is not None
        run_json = json.loads((Path(fold.run_dir) / "run.json").read_text("utf-8"))
        assert run_json["status"] == "completed"
        assert run_json["config"]["name"] == f"det_cv_fold{fold.fold}"
        assert run_json["metrics"]["map50"] == pytest.approx(fold.metrics["map50"])
    starts = [e for e in events if e["event"] == "trial_start"]
    assert [e["trial_index"] for e in starts] == [0, 1]
    assert not (tmp_path / "models" / FOLD_DATA_DIR).exists()
