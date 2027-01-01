from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torchvision.transforms as T
from loguru import logger
from numpy.typing import NDArray
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from visionforge.blocks._cv_common import fold_drop_last, fold_metric_stats
from visionforge.blocks._search_utils import (
    make_trial_progress_wrapper,
    with_history_error,
)
from visionforge.blocks.base import ExperimentBlock
from visionforge.core.cancellation import (
    STOPPED,
    STOPPED_NOTE,
    is_cancelled,
    job_was_stopped,
)
from visionforge.core.data import (
    _build_transforms,
    _check_training_class_count,
    _make_preprocessing_transform,
    resolve_num_workers,
)
from visionforge.core.dataset_audit import load_group_manifest
from visionforge.core.evaluator import Evaluator
from visionforge.core.pin_memory import pin_memory_for
from visionforge.core.run_groups import write_run_group
from visionforge.core.strict_json import dumps_strict
from visionforge.core.trainer import Trainer, TrainResult, seed_before_building
from visionforge.models.factory import ModelFactory
from visionforge.utils.config import CrossValidationConfig, DataConfig, ExperimentConfig


def _split_pool(
    dataset: ImageFolder, data: DataConfig, cv: CrossValidationConfig
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    indices = np.arange(len(dataset))
    targets = np.array(dataset.targets)
    options = {
        "n_splits": cv.n_folds,
        "shuffle": cv.shuffle,
        "random_state": cv.fold_seed if cv.shuffle else None,
    }
    if cv.group_manifest is not None:
        groups = load_group_manifest(
            data.base_dir,
            cv.group_manifest,
            [Path(path) for path, _ in dataset.samples],
            allow_other_images=True,
        )
        if len(set(groups)) < cv.n_folds:
            raise ValueError(
                f"Grouped CV requires at least {cv.n_folds} distinct groups; "
                f"found {len(set(groups))}."
            )
        if cv.stratified:
            grouped = StratifiedGroupKFold(**options)
        elif "shuffle" in inspect.signature(GroupKFold).parameters:
            grouped = GroupKFold(**options)
        else:
            if cv.shuffle:
                raise ValueError(
                    "Shuffled GroupKFold requires scikit-learn>=1.6; "
                    "set cross_validation.shuffle=false or upgrade scikit-learn."
                )
            grouped = GroupKFold(n_splits=cv.n_folds)
        return cast(
            Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]],
            grouped.split(indices, targets, groups),
        )
    if cv.stratified:
        split_iter = StratifiedKFold(**options).split(indices, targets)
    else:
        split_iter = KFold(**options).split(indices)
    return cast(Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]], split_iter)


def _load_selected_weights(
    model: torch.nn.Module, result: TrainResult, select_on: str
) -> None:
    """Put the weights that score the fold into ``model`` (ADR-242).

    "last" scores the weights the model holds after its final epoch; only
    "best" reloads the checkpoint the fold's own validation split chose.
    """
    if select_on != "best":
        return
    state_dict = torch.load(
        str(result.model_path), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)


def _selected_epoch(result: TrainResult, select_on: str) -> int:
    """The epoch whose weights score the fold (ADR-242).

    A fold trains from epoch 1 and never resumes, so its last epoch is the
    number of epochs it ran.
    """
    return result.best_epoch if select_on == "best" else result.total_epochs


class _FoldDataModule:
    """Thin data module adapter for a single CV fold."""

    def __init__(
        self,
        train_subset: Subset,  # type: ignore[type-arg]
        val_subset: Subset,  # type: ignore[type-arg]
        fold_mean: list[float],
        fold_std: list[float],
        config: ExperimentConfig,
        num_workers: int = 0,
    ) -> None:
        # The same builder as a single run (core.data._build_transforms), so the
        # fold honours `transforms.augment` and `data.preprocessing` (ADR-083);
        # only the normalisation is the fold's own, measured on its train split.
        tc = config.data.transforms.model_copy(
            update={"normalize_mean": list(fold_mean), "normalize_std": list(fold_std)}
        )
        preprocessing = config.data.preprocessing
        train_transform = _build_transforms(
            tc, is_train=True, preprocessing=preprocessing
        )
        val_transform = _build_transforms(
            tc, is_train=False, preprocessing=preprocessing
        )

        # Rebind transforms on the underlying ImageFolder via index remapping.
        # Subset doesn't expose transform directly, so we wrap with a transformed copy.
        import copy

        train_ds: ImageFolder = train_subset.dataset  # type: ignore[assignment]
        val_ds: ImageFolder = val_subset.dataset  # type: ignore[assignment]

        self._train_ds = copy.copy(train_ds)
        self._train_ds.transform = train_transform
        self._train_ds.samples = [train_ds.samples[i] for i in train_subset.indices]
        self._train_ds.targets = [train_ds.targets[i] for i in train_subset.indices]

        self._val_ds = copy.copy(val_ds)
        self._val_ds.transform = val_transform
        self._val_ds.samples = [val_ds.samples[i] for i in val_subset.indices]
        self._val_ds.targets = [val_ds.targets[i] for i in val_subset.indices]

        self._batch_size = config.training.batch_size
        # Already resolved by the caller (`resolve_num_workers`): the raw
        # config value can be -1, which DataLoader refuses.
        self._num_workers = num_workers
        self._pin_memory = pin_memory_for(config.data.pin_memory, config.device)
        self._class_names: list[str] = list(train_ds.classes)

    def train_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """DataLoader for the fold's training split (shuffled).

        Drops the trailing partial batch by the rule every K-fold shares
        (``fold_drop_last``): a batch of one breaks BatchNorm in train mode.
        """
        return DataLoader(
            self._train_ds,
            batch_size=self._batch_size,
            shuffle=True,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            drop_last=fold_drop_last(len(self._train_ds), self._batch_size),
        )

    def val_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """DataLoader for the fold's validation split."""
        return DataLoader(
            self._val_ds,
            batch_size=self._batch_size,
            shuffle=False,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
        )

    def test_loader(self) -> DataLoader:  # type: ignore[type-arg]
        """Alias for val_loader — CV has no separate test set per fold."""
        return self.val_loader()

    @property
    def class_names(self) -> list[str]:
        """Ordered class names from the training dataset."""
        return self._class_names


def _statistics_view(data_cfg: DataConfig) -> T.Compose:
    """The view the fold statistics are measured on: what the model is fed.

    Preprocessing, resize and centre crop, then ToTensor, without augmentation
    or normalisation. Reading the pool with ToTensor alone measured pixels the
    model never sees and could not batch images of different sizes.
    """
    size = data_cfg.transforms.image_size
    steps: list[Callable[..., Any]] = []
    if data_cfg.preprocessing.steps:
        steps.append(_make_preprocessing_transform(data_cfg.preprocessing))
    steps += [T.Resize(size), T.CenterCrop(size), T.ToTensor()]
    return T.Compose(steps)


def _compute_fold_stats(
    dataset: ImageFolder, train_indices: list[int], num_workers: int
) -> tuple[list[float], list[float]]:
    """Compute per-channel mean and std from train-fold images only.

    Args:
        dataset: full ImageFolder loaded with ``_statistics_view``.
        train_indices: indices belonging to this fold's training set.

    Returns:
        Tuple of (mean, std) each as a 3-element list of floats.
    """
    subset = Subset(dataset, train_indices)
    loader = DataLoader(
        subset,
        batch_size=256,
        shuffle=False,  # order doesn't matter for stats, but must be deterministic
        num_workers=num_workers,
    )

    # Welford online algorithm for numerical stability.
    count = 0
    mean = torch.zeros(3)
    M2 = torch.zeros(3)

    for imgs, _ in loader:
        # imgs: [B, C, H, W]
        pixels = imgs.permute(1, 0, 2, 3).reshape(3, -1)  # [3, B*H*W]
        batch_mean = pixels.mean(dim=1)
        batch_var = pixels.var(dim=1, unbiased=False)
        batch_count = pixels.size(1)

        # Parallel Welford update.
        delta = batch_mean - mean
        new_count = count + batch_count
        mean = mean + delta * batch_count / new_count
        M2 = M2 + batch_var * batch_count + delta**2 * count * batch_count / new_count
        count = new_count

    std = (M2 / count).sqrt()

    # Guard against zero std (e.g. all-black synthetic images).
    std = torch.clamp(std, min=1e-6)

    return mean.tolist(), std.tolist()


class CrossValidationBlock(ExperimentBlock):
    """K-Fold and Stratified K-Fold cross-validation experiment block."""

    def setup(self, config: ExperimentConfig) -> None:
        """Validate config and initialise fold state.

        Raises:
            ValueError: if cross_validation config is missing.
        """
        if config.cross_validation is None:
            raise ValueError(
                "CrossValidationBlock requires cross_validation to be set in ExperimentConfig."
            )
        self._config = config
        self._fold_results: list[dict[str, Any]] = []
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None
        self._group_report: dict[str, Any] | None = None
        self._history_error: str | None = None

    def run(self) -> None:
        """Execute all folds and write cv_summary.json."""
        cv = self._config.cross_validation
        assert cv is not None

        data_cfg = self._config.data
        pool_dir = data_cfg.base_dir / data_cfg.train_dir

        # Read in the model's view without normalisation: used for the targets
        # and the fold statistics; each fold rebinds its own transforms.
        raw_dataset = ImageFolder(str(pool_dir), transform=_statistics_view(data_cfg))
        _check_training_class_count(raw_dataset, self._config)
        split_iter = _split_pool(raw_dataset, data_cfg, cv)

        base_name = self._config.name

        for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
            train_indices = train_idx.tolist()
            val_indices = val_idx.tolist()

            # trial_start/trial_end is the vocabulary the GUI overlay tracks
            # (same contract as grid/random search); the wrapped callback below
            # streams each fold's epochs annotated with trial context.
            if self._progress_callback is not None:
                self._progress_callback(
                    {
                        "event": "trial_start",
                        "trial_index": fold_idx,
                        "total_trials": cv.n_folds,
                        "overrides": {"fold": fold_idx + 1},
                    }
                )

            fold_record: dict[str, Any] = {
                "fold": fold_idx,
                "train_size": len(train_indices),
                "val_size": len(val_indices),
                "status": "failed",
                "error": "",
                # Epochs the fold's trainer ran (early stopping and a user stop
                # both cut it short); 0 for a fold that died before training.
                "epochs_completed": 0,
                # The rule that picked the scored epoch, and that epoch
                # (ADR-242); None for a fold that scored nothing.
                "select_on": cv.select_on,
                "selected_epoch": None,
                "best_val_loss": None,
                "accuracy": None,
                "f1": None,
            }

            # Whether the fold's trainer got as far as emitting its own "end",
            # which the wrapper turns into this fold's trial_end, and whether
            # the stop cut it short.
            trained = False
            cut = False
            try:
                # The same policy as DataModule: -1 ("automático") becomes what
                # the machine affords, and a small fold loads in-process.
                workers = resolve_num_workers(data_cfg.num_workers, len(train_indices))
                fold_mean, fold_std = _compute_fold_stats(
                    raw_dataset, train_indices, workers
                )

                fold_raw: dict[str, Any] = self._config.model_dump(mode="json")
                fold_raw["name"] = f"{base_name}_fold{fold_idx}"
                fold_raw["data"]["transforms"]["normalize_mean"] = fold_mean
                fold_raw["data"]["transforms"]["normalize_std"] = fold_std
                fold_raw["output"]["models_dir"] = str(
                    self._config.output.models_dir / base_name / f"fold{fold_idx}"
                )
                fold_raw["output"]["graphics_dir"] = str(
                    self._config.output.graphics_dir / base_name / f"fold{fold_idx}"
                )
                fold_raw["output"]["logs_dir"] = str(
                    self._config.output.logs_dir / base_name / f"fold{fold_idx}"
                )
                fold_raw["output"]["reports_dir"] = str(
                    self._config.output.reports_dir / base_name / f"fold{fold_idx}"
                )

                fold_config = ExperimentConfig.model_validate(fold_raw)

                train_subset = Subset(raw_dataset, train_indices)
                val_subset = Subset(raw_dataset, val_indices)
                fold_data = _FoldDataModule(
                    train_subset,
                    val_subset,
                    fold_mean,
                    fold_std,
                    fold_config,
                    num_workers=workers,
                )

                seed_before_building(fold_config.training)
                model = ModelFactory.create(fold_config.model)
                train_result = Trainer(fold_config).fit(
                    model,
                    fold_data,
                    progress_callback=make_trial_progress_wrapper(
                        self._progress_callback, fold_idx, cv.n_folds
                    ),
                    cancel_token=self._cancel_token,
                )
                trained = True
                # The fold's own run folder: its run.json holds the device,
                # environment and dataset fingerprint the K-fold's run.json
                # reports for the whole job.
                fold_record["run_dir"] = str(train_result.model_path.parent)
                fold_record["epochs_completed"] = train_result.total_epochs
                cut = train_result.stopped
                # 0 epochs only when stopped before the first: nothing to score.
                if train_result.total_epochs:
                    _load_selected_weights(model, train_result, cv.select_on)
                    eval_result = Evaluator(fold_config).evaluate(
                        model, fold_data.val_loader()
                    )

                    fold_record["status"] = "success"
                    fold_record["selected_epoch"] = _selected_epoch(
                        train_result, cv.select_on
                    )
                    fold_record["best_val_loss"] = train_result.best_val_loss
                    fold_record["accuracy"] = eval_result.accuracy
                    fold_record["f1"] = eval_result.f1

                    logger.info(
                        "Fold {}/{} succeeded: val_loss={:.4f} accuracy={:.4f}",
                        fold_idx + 1,
                        cv.n_folds,
                        train_result.best_val_loss,
                        eval_result.accuracy,
                    )

            except Exception as exc:  # noqa: BLE001
                fold_record["error"] = str(exc)
                # An error is a failure even inside the stop window (ADR-111).
                cut = False
                logger.warning("Fold {}/{} failed: {}", fold_idx + 1, cv.n_folds, exc)

            finally:
                torch.cuda.empty_cache()

            # A fold the stop cut keeps its record but is not a fold of this
            # K-fold any more (ADR-111). One whose stop landed in its last epoch,
            # or in the evaluation after it, finished and counts.
            if cut:
                fold_record["status"] = STOPPED
                fold_record["error"] = STOPPED_NOTE

            # A fold whose Trainer finished emitted its own end, rewritten to
            # trial_end; one that died first is closed here, exactly once.
            if not trained and self._progress_callback is not None:
                self._progress_callback(
                    {
                        "event": "trial_end",
                        "trial_index": fold_idx,
                        "total_trials": cv.n_folds,
                        "status": fold_record["status"],
                    }
                )

            self._fold_results.append(fold_record)

            if is_cancelled(self._cancel_token):
                logger.info(
                    "K-fold stopped after {} of {} folds.",
                    len(self._fold_results),
                    cv.n_folds,
                )
                break

        # Single terminal 'end' after all folds so the GUI closes the SSE
        # stream once — inner fold 'end's were rewritten to 'trial_end'.
        if self._progress_callback is not None:
            self._progress_callback(
                {
                    "event": "end",
                    "total_epochs": 0,
                    "total_trials": len(self._fold_results),
                }
            )

        self._write_summary(base_name)
        # Also emit a top-level run.json so /api/runs picks the CV experiment
        # up alongside classification runs. Without this, CV results never
        # surface in the HistoryOverlay despite producing real metrics.
        self._group_report = self._write_top_level_run_json(base_name)

    def group_report(self) -> dict[str, Any]:
        """The report the K-fold's History group is written from, after ``run()``.

        The shape every task K-fold's ``finish_kfold`` report has (``n_folds``,
        ``fold_results``, ``aggregate``, ``report_dir``...): what
        ``visionforge reproduce`` compares with the record (ADR-271).

        Raises:
            RuntimeError: before ``run()`` wrote the group.
        """
        if self._group_report is None:
            raise RuntimeError("CrossValidationBlock: run() has not written the group.")
        return self._group_report

    def report(self) -> dict[str, Any]:
        """Return aggregated cross-validation metrics.

        A K-fold stopped before any fold finished is reported with no mean
        rather than as a failure: the researcher asked for the stop (ADR-111).

        Raises:
            RuntimeError: if all folds failed and the stop cut nothing.
        """
        successful = [r for r in self._fold_results if r["status"] == "success"]
        stopped = self._stopped()
        if not successful and not stopped:
            raise RuntimeError(
                "CrossValidationBlock: all folds failed — no metrics available."
            )

        acc = fold_metric_stats([r["accuracy"] for r in successful])
        f1 = fold_metric_stats([r["f1"] for r in successful])

        report = {
            "fold_results": self._fold_results,
            "n_folds_ok": len(successful),
            "mean_accuracy": acc["mean"],
            "std_accuracy": acc["std"],
            "n_non_finite_accuracy": acc["n_non_finite"],
            "mean_f1": f1["mean"],
            "std_f1": f1["std"],
            "n_non_finite_f1": f1["n_non_finite"],
            "std_ddof": 1,
            # The stop cut this job (ADR-111): a unit was cut, or units were
            # left unrun -- all of them, if it landed in the first.
            "stopped": stopped,
        }
        return with_history_error(report, self._history_error)

    # ── private ───────────────────────────────────────────────────────────────

    def _stopped(self) -> bool:
        """Whether the stop cut this K-fold: a fold cut, or folds left unrun."""
        cv = self._config.cross_validation
        assert cv is not None
        return job_was_stopped(
            [r["status"] for r in self._fold_results], cv.n_folds, self._cancel_token
        )

    def _write_summary(self, base_name: str) -> None:
        """Write cv_summary.json to reports_dir / base_name."""
        out_dir = self._config.output.reports_dir / base_name
        out_dir.mkdir(parents=True, exist_ok=True)

        successful = [r for r in self._fold_results if r["status"] == "success"]
        acc = fold_metric_stats([r["accuracy"] for r in successful])
        f1 = fold_metric_stats([r["f1"] for r in successful])

        cv = self._config.cross_validation
        assert cv is not None

        summary: dict[str, Any] = {
            "experiment": base_name,
            "n_folds": cv.n_folds,
            "select_on": cv.select_on,
            "folds": self._fold_results,
            "aggregate": {
                "n": acc["n"],
                # Runs before ADR-111 wrote the population std (ddof=0).
                "std_ddof": 1,
                "mean_accuracy": acc["mean"],
                "std_accuracy": acc["std"],
                "n_non_finite_accuracy": acc["n_non_finite"],
                "mean_f1": f1["mean"],
                "std_f1": f1["std"],
                "n_non_finite_f1": f1["n_non_finite"],
            },
        }

        (out_dir / "cv_summary.json").write_text(
            dumps_strict(summary), encoding="utf-8"
        )

    def _write_top_level_run_json(self, base_name: str) -> dict[str, Any]:
        """Write the K-fold's History entry, its folds tagged under it (ADR-123).

        A group like a replicate set's: one folder per job, so two K-folds of
        the same name stay apart, and each fold's run carries the group id. The
        keys older readers of this run.json use (``metrics.fold_results``,
        ``metrics.cv_aggregate``, ``best_val_loss``) are kept beside the group.

        It is the last step of a job whose folds and summary are done, so a
        failure is logged and kept for ``report()`` instead of raised (ADR-278).
        """
        successful = [r for r in self._fold_results if r["status"] == "success"]
        acc = fold_metric_stats([r["accuracy"] for r in successful])
        f1 = fold_metric_stats([r["f1"] for r in successful])
        val_losses = [
            r["best_val_loss"] for r in successful if r["best_val_loss"] is not None
        ]

        cv = self._config.cross_validation
        assert cv is not None

        stopped = self._stopped()

        report: dict[str, Any] = {
            "metric": "accuracy",
            "n_folds": cv.n_folds,
            # Read by the LaTeX caption; a report without it predates ADR-242
            # and selected each fold's best epoch.
            "select_on": cv.select_on,
            # How the folds were drawn, copied into the group (ADR-268).
            "shuffle": cv.shuffle,
            "fold_seed": cv.fold_seed,
            "fold_results": [
                {
                    "fold": r["fold"],
                    "status": r["status"],
                    "run_dir": r.get("run_dir"),
                    "error": r.get("error") or "",
                    "select_on": r["select_on"],
                    "selected_epoch": r["selected_epoch"],
                    # The fold's images, copied into its group child (ADR-287).
                    "train_size": r.get("train_size"),
                    "val_size": r.get("val_size"),
                    "metrics": {
                        k: r[k]
                        for k in ("accuracy", "f1", "best_val_loss")
                        if r.get(k) is not None
                    },
                }
                for r in self._fold_results
            ],
            "aggregate": ({"accuracy": acc, "f1": f1} if successful else {}),
            "stopped": stopped,
            "report_dir": str(self._config.output.reports_dir / base_name),
        }
        try:
            write_run_group(
                kind="kfold",
                group_id=f"{base_name}_cv_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
                name=base_name,
                config=self._config.model_dump(mode="json"),
                report=report,
                report_json=self._config.output.reports_dir
                / base_name
                / "cv_summary.json",
                models_dir=self._config.output.models_dir,
                # A K-fold the researcher stopped did what was asked of it, even
                # with no fold finished; only genuine failures make it "failed".
                status="completed" if successful or stopped else "failed",
                extra_metrics={
                    "best_val_loss": float(np.mean(val_losses)) if val_losses else None,
                    # The per-fold breakdown the run detail and the model card read.
                    "fold_results": self._fold_results,
                    # Means and stds are over the n_folds_ok folds only; a stopped
                    # run lists fewer folds than n_folds (ADR-111).
                    "cv_aggregate": {
                        "n_folds": cv.n_folds,
                        "n_folds_ok": len(successful),
                        "n_folds_failed": sum(
                            1 for r in self._fold_results if r["status"] == "failed"
                        ),
                        "n_folds_stopped": sum(
                            1 for r in self._fold_results if r["status"] == STOPPED
                        ),
                        # Runs before ADR-111 wrote the population std (ddof=0).
                        "std_ddof": 1,
                        "mean_accuracy": acc["mean"],
                        "std_accuracy": acc["std"],
                        "n_non_finite_accuracy": acc["n_non_finite"],
                        "mean_f1": f1["mean"],
                        "std_f1": f1["std"],
                        "n_non_finite_f1": f1["n_non_finite"],
                    },
                },
            )
        # cv_summary.json is on disk; do not fail the job (ADR-278)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not write the History entry of {}", base_name)
            self._history_error = f"{type(exc).__name__}: {exc}"
        return report


__all__ = ["CrossValidationBlock"]
