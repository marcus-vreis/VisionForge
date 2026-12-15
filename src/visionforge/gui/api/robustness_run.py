"""Robustness suite of a classification run (ADR-286).

The run's checkpoint scores the run's own test split clean and then under each
corruption and severity asked for (``core.robustness``). Each pass becomes one
entry of ``run.json`` ``tests[]``: the keys a holdout test writes, plus
``robustness`` (the corruption, its severity, the primary metric, its clean
value and the relative drop) and ``metric_cis`` when the split is large enough
for an interval.

Torch, the evaluator and the model factory are imported inside the executor, so
importing the route module stays light (#260).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, Field, field_validator

from visionforge.core.corruptions import CORRUPTION_NAMES, MAX_SEVERITY, CorruptionName
from visionforge.core.run_record_version import load_run_record
from visionforge.core.strict_json import dumps_strict
from visionforge.gui.api.run_history import RUN_FILENAME
from visionforge.gui.api.run_history import run_task as _run_task
from visionforge.utils.config import DataConfig, ExperimentConfig
from visionforge.utils.messages import tr

if TYPE_CHECKING:
    from visionforge.core.robustness import RobustnessCase

Severity = Annotated[int, Field(ge=1, le=MAX_SEVERITY)]


class RobustnessRequest(BaseModel):
    """Which corruptions and severities to score the run's test split under."""

    perturbations: list[CorruptionName] = Field(
        default_factory=lambda: list(CORRUPTION_NAMES), min_length=1
    )
    severities: list[Severity] = Field(
        default_factory=lambda: list(range(1, MAX_SEVERITY + 1)), min_length=1
    )

    @field_validator("perturbations", "severities")
    @classmethod
    def _once_each(cls, values: list[Any]) -> list[Any]:
        """Drop repeats, keeping the order asked for."""
        return list(dict.fromkeys(values))


class RobustnessResponse(BaseModel):
    """The suite as written: the entries appended to ``tests[]``, clean first."""

    run_id: str
    suite_id: str
    metric: str
    tests: list[dict[str, Any]]


def execute_robustness(run_dir: Path, req: RobustnessRequest) -> RobustnessResponse:
    """Score the run's test split clean and under each corruption; append the entries.

    Raises:
        ValueError: not a classification run, no dataset folder recorded, or a
            record of a newer contract.
        FileNotFoundError: no checkpoint, or the test split is gone.
    """
    import torch

    from visionforge.blocks.classification_runner import ClassificationRunner
    from visionforge.core.data import class_folder_test_loader
    from visionforge.core.robustness import evaluate_under_corruptions
    from visionforge.gui.api.evaluation_routes import _gradcam_class_names
    from visionforge.models.factory import ModelFactory

    run_json = run_dir / RUN_FILENAME
    data = load_run_record(run_json)
    if _run_task(data) != "classification":
        raise ValueError(tr("robustness.classification_only"))
    checkpoint = (data.get("artifacts") or {}).get("model")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(
            tr("testrun.no_checkpoint", run=run_dir.name, model=repr(checkpoint))
        )
    test_split = _test_split(data)

    config = ExperimentConfig.model_validate(data["config"])
    class_names = _gradcam_class_names(data) or sorted(
        p.name for p in test_split.iterdir() if p.is_dir()
    )
    # The checkpoint holds every weight: building the pretrained architecture
    # would only download what is overwritten next.
    model = ModelFactory.create(config.model.model_copy(update={"pretrained": False}))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    loader = class_folder_test_loader(config, test_split, class_names, normalize=False)
    cases = [
        (name, severity) for name in req.perturbations for severity in req.severities
    ]
    results = evaluate_under_corruptions(model, loader, config, cases)

    metric = ClassificationRunner().primary_metric()
    suite_id, entries = _entries(results, metric, test_split)
    # Read again: a test appended while the suite ran must not be lost.
    record = load_run_record(run_json)
    record.setdefault("tests", []).extend(entries)
    run_json.write_text(dumps_strict(record, indent=2), encoding="utf-8")
    return RobustnessResponse(
        run_id=run_dir.name, suite_id=suite_id, metric=metric, tests=entries
    )


def _test_split(data: dict[str, Any]) -> Path:
    """The test split folder the run's config names.

    Raises:
        ValueError: the run kept no ``data.base_dir``.
        FileNotFoundError: the folder is not there.
    """
    data_config = (data.get("config") or {}).get("data") or {}
    base_dir = data_config.get("base_dir")
    if not base_dir:
        raise ValueError(tr("suspects.no_base_dir"))
    test_dir = data_config.get("test_dir", DataConfig.model_fields["test_dir"].default)
    folder = Path(base_dir) / str(test_dir)
    if not folder.is_dir():
        raise FileNotFoundError(tr("testrun.path_not_found", path=folder))
    return folder


def _entries(
    results: list[RobustnessCase], metric: str, test_split: Path
) -> tuple[str, list[dict[str, Any]]]:
    """The suite id and one ``tests[]`` entry per pass; ``results[0]`` is the clean one."""
    from visionforge.core.robustness import CLEAN, CORRUPTION_SEED, relative_drop

    stamp = datetime.now()
    suite_id = f"robustness_{stamp.strftime('%Y%m%d_%H%M%S_%f')}"
    clean_value = results[0].metrics.get(metric)
    base_dir = str(test_split.resolve())
    entries: list[dict[str, Any]] = []
    for case in results:
        value = case.metrics.get(metric)
        clean = case.severity == 0
        tag = CLEAN if clean else f"{case.perturbation}_s{case.severity}"
        entry: dict[str, Any] = {
            "test_id": f"{suite_id}_{tag}",
            "label": CLEAN if clean else f"{case.perturbation} s{case.severity}",
            "base_dir": base_dir,
            "timestamp": stamp.isoformat(),
            "metrics": dict(case.metrics),
            "artifacts": {},
            "robustness": {
                "suite_id": suite_id,
                "perturbation": case.perturbation,
                "severity": case.severity,
                "seed": CORRUPTION_SEED,
                "metric": metric,
                "value": value,
                "clean_value": clean_value,
                "relative_drop": relative_drop(clean_value, value),
            },
        }
        if case.metric_cis:
            entry["metric_cis"] = {
                name: interval.to_dict() for name, interval in case.metric_cis.items()
            }
        entries.append(entry)
    return suite_id, entries


__all__ = ["RobustnessRequest", "RobustnessResponse", "execute_robustness"]
