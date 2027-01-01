"""Strategy parity between the GUI and `visionforge run` (criterion 2 of `1.0.0`).

``MATRIX`` states, once, what each of the five strategies is for each of the
five built-in tasks: supported, refused on purpose, or absent. Every surface is
checked against that one cell, so a strategy that one surface offers and the
other does not fails here. Nothing trains:

- the HTTP API: each request goes through its route's validation and stops at
  ``submission._submit_job``, which a recorder replaces;
- the GUI panels: the strategy options each task panel lists and the handlers
  ``App.tsx`` wires to them, read from the TSX source;
- ``visionforge run``: a plain config through ``build_task_block`` (the block
  the command would run), a strategy envelope through ``main`` up to the
  orchestrator, which a sentinel replaces.

A refusal is asserted by its message. The inventory tests fail when a task, a
strategy, a route or a panel option appears that the matrix does not place.
The same matrix is published in ``docs/dev/DOMAIN.md``; a test keeps them equal.
"""

from __future__ import annotations

import contextvars
import importlib
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import pytest
import yaml
from fastapi.testclient import TestClient

import visionforge.__main__ as main_mod
import visionforge.cli_strategies as cli
from visionforge.gui.api import strategy_routes, submission
from visionforge.gui.api.schemas import RunResponse
from visionforge.utils.anomaly_config import AnomalyConfig
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.detection_config import DetectionConfig
from visionforge.utils.messages import message, using_lang
from visionforge.utils.regression_config import RegressionConfig
from visionforge.utils.segmentation_config import SegmentationConfig
from visionforge.utils.selftest import TASKS as SELFTEST_TASKS
from visionforge.utils.selftest import build_cases

_ROOT = Path(__file__).resolve().parent.parent
_FRONTEND = _ROOT / "frontend" / "src"
_DOMAIN = _ROOT / "docs" / "dev" / "DOMAIN.md"

CLASSIFICATION = "classification"
REGRESSION = "regression"
SEGMENTATION = "segmentation"
ANOMALY = "anomaly"
DETECTION = "detection"
TASKS = (CLASSIFICATION, REGRESSION, SEGMENTATION, ANOMALY, DETECTION)

SINGLE = "single"
REPLICATES = "replicates"
PAIRED = "paired_comparison"
SWEEP = "sweep"
KFOLD = "kfold"
STRATEGIES = (SINGLE, REPLICATES, PAIRED, SWEEP, KFOLD)

Status = Literal["supported", "refused", "absent"]
SUPPORTED: Status = "supported"
REFUSED: Status = "refused"
ABSENT: Status = "absent"


@dataclass(frozen=True)
class Cell:
    """What one strategy is for one task, the same on both surfaces."""

    status: Status
    # The decision that keeps the cell from being "supported".
    adr: str = ""
    # The catalog key both surfaces answer a refused cell with.
    message_key: str = ""


_YES = Cell(SUPPORTED)
# ADR-131: anomaly has no labelled validation split, so a sweep would rank
# its trials on test AUROC. The route answers 422, the command exits 2.
_ANOMALY_SWEEP = Cell(REFUSED, "ADR-131", "sweep.anomaly_selection_unavailable")
# ADR-269: anomaly trains on normal images only and labels only its test split,
# so a fold of the training images measures nothing. Outside "where
# statistically valid": no route, no panel option, and the command exits 2
# saying why.
_ANOMALY_KFOLD = Cell(ABSENT, "ADR-269", "cli.cv_anomaly")

MATRIX: dict[str, dict[str, Cell]] = {
    CLASSIFICATION: dict.fromkeys(STRATEGIES, _YES),
    REGRESSION: dict.fromkeys(STRATEGIES, _YES),
    SEGMENTATION: dict.fromkeys(STRATEGIES, _YES),
    ANOMALY: {
        SINGLE: _YES,
        REPLICATES: _YES,
        PAIRED: _YES,
        SWEEP: _ANOMALY_SWEEP,
        KFOLD: _ANOMALY_KFOLD,
    },
    DETECTION: {
        SINGLE: _YES,
        REPLICATES: _YES,
        PAIRED: _YES,
        SWEEP: _YES,
        # ADR-270: folds divide the train images (ADR-041 had deferred it).
        KFOLD: _YES,
    },
}

_CELLS = [(task, strategy) for task in TASKS for strategy in STRATEGIES]
# The tasks whose K-fold is an envelope kind, as the command names them.
_CV_TASKS = f"{REGRESSION}, {SEGMENTATION}, {DETECTION}"

# Classification runs K-fold and its searches as blocks of a plain run, in the
# GUI (`POST /api/experiment/run`) and in a plain YAML for `visionforge run`.
_CLASSIFICATION_BLOCK = {
    SINGLE: ("classification",),
    KFOLD: ("cross_validation",),
    SWEEP: ("grid_search", "random_search"),
}
# What every other value of `ExperimentConfig.block` is: none of the five.
_OTHER_BLOCKS = frozenset(
    {"transfer_learning", "model_comparison", "batch_prediction", "export_onnx"}
)
_LR = "training.learning_rate"


# ── requests ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def base_configs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """Each task's self-test config, over a tiny dataset built on disk."""
    workdir = tmp_path_factory.mktemp("parity")
    cases = build_cases(workdir, TASKS, ("simple",))
    configs = {case.task: dict(case.payload) for case in cases}
    assert set(configs) == set(TASKS)
    for task in (REGRESSION, SEGMENTATION, ANOMALY, DETECTION):
        # `visionforge run` dispatches on `task`; the routes default it.
        configs[task]["task"] = task
    return configs


def _block_config(base: dict[str, Any], block: str) -> dict[str, Any]:
    """The classification config that runs ``block``, with a small setup."""
    setups: dict[str, dict[str, Any]] = {
        "classification": {},
        "cross_validation": {"cross_validation": {"n_folds": 2, "fold_seed": 0}},
        "grid_search": {"grid_search": {"hyperparameters": {_LR: [0.001, 0.002]}}},
        "random_search": {
            "random_search": {
                "n_trials": 2,
                "search_space": {_LR: {"type": "choice", "options": [0.001, 0.002]}},
            }
        },
    }
    return {**base, "block": block, **setups[block]}


def _options(strategy: str) -> dict[str, Any]:
    """The options of a strategy request, the same in HTTP and in YAML."""
    options: dict[str, dict[str, Any]] = {
        REPLICATES: {"seeds": [1, 2]},
        PAIRED: {
            "seeds": [1, 2],
            "variants": {"baseline": {}, "lr_high": {_LR: 0.002}},
        },
        SWEEP: {"mode": "grid", "search_space": {_LR: [0.001, 0.002]}},
        KFOLD: {"n_folds": 2, "shuffle": True, "fold_seed": 0},
    }
    return options[strategy]


_ROUTE_SUFFIX = {
    SINGLE: "run",
    REPLICATES: "replicates",
    PAIRED: "replicated-comparison",
    SWEEP: "sweep",
    KFOLD: "cv",
}


def gui_requests(
    task: str, strategy: str, base: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    """``(path, body)`` of each request that asks the server for the cell."""
    if task == CLASSIFICATION and strategy in _CLASSIFICATION_BLOCK:
        return [
            ("/api/experiment/run", _block_config(base, block))
            for block in _CLASSIFICATION_BLOCK[strategy]
        ]
    path = f"/api/{task}/{_ROUTE_SUFFIX[strategy]}"
    if strategy == SINGLE:
        return [(path, base)]
    return [(path, {"config": base, **_options(strategy)})]


def _gui_path(task: str, strategy: str) -> str:
    if task == CLASSIFICATION and strategy in _CLASSIFICATION_BLOCK:
        return "/api/experiment/run"
    return f"/api/{task}/{_ROUTE_SUFFIX[strategy]}"


# ── HTTP API ────────────────────────────────────────────────────────────────


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The ``(task, strategy)`` of each job a route queued; nothing runs."""
    from visionforge.gui import security

    monkeypatch.setattr(
        security, "DEFAULT_POLICY", security.HostPolicy(extra=frozenset({"testserver"}))
    )
    seen: list[tuple[str, str]] = []

    def record(
        run_id: str, label: str, task: str, strategy: str, start: Any, **_: Any
    ) -> RunResponse:
        seen.append((task, strategy))
        return RunResponse(run_id=run_id, status="queued")

    monkeypatch.setattr(submission, "_submit_job", record)
    return seen


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    from visionforge.gui.server import app

    yield TestClient(app, raise_server_exceptions=True)


def _queued_label(task: str, strategy: str, path: str, body: dict[str, Any]) -> str:
    """The strategy name the queue records for a request that was accepted."""
    if path == "/api/experiment/run":
        return str(body["block"])
    return {
        SINGLE: "simple",
        REPLICATES: "replicates",
        PAIRED: "replicated-comparison",
        SWEEP: "sweep:grid",
        KFOLD: "cv",
    }[strategy]


@pytest.mark.parametrize(("task", "strategy"), _CELLS)
def test_the_api_answers_each_cell_as_the_matrix_says(
    task: str,
    strategy: str,
    base_configs: dict[str, dict[str, Any]],
    client: TestClient,
    submitted: list[tuple[str, str]],
) -> None:
    cell = MATRIX[task][strategy]
    for path, body in gui_requests(task, strategy, base_configs[task]):
        submitted.clear()
        with using_lang("en"):
            resp = client.post(path, json=body, headers={"X-VF-Lang": "en"})
        if cell.status == SUPPORTED:
            assert resp.status_code == 200, resp.text
            assert submitted == [(task, _queued_label(task, strategy, path, body))]
        elif cell.status == REFUSED:
            assert resp.status_code == 422, resp.text
            assert resp.json()["detail"] == message("en", cell.message_key)
            assert submitted == []
        else:
            # No route: the SPA's catch-all answers the POST with 405.
            assert resp.status_code in (404, 405), resp.text
            assert submitted == []


def _task_post_routes() -> set[str]:
    """Every POST route of the app that starts a job for a built-in task."""
    from visionforge.gui.server import app

    pattern = re.compile(
        r"^/api/(experiment/run$|(classification|regression|segmentation"
        r"|anomaly|detection)/)"
    )
    # The OpenAPI document, not ``app.routes``: newer FastAPI hides an included
    # router's children there (tests/gui/test_server_mode.py).
    paths: dict[str, dict[str, Any]] = app.openapi()["paths"]
    return {
        path
        for path, operations in paths.items()
        if pattern.match(path) and "post" in operations and "/dataset/" not in path
    }


# The single-seed model comparison of ADR-044: outside the five strategies.
_COMPARE_ROUTES = {
    f"/api/{task}/compare" for task in (REGRESSION, SEGMENTATION, ANOMALY, DETECTION)
}


def test_every_task_route_is_a_cell_of_the_matrix() -> None:
    expected = {
        _gui_path(task, strategy)
        for task, strategy in _CELLS
        if MATRIX[task][strategy].status != ABSENT
    }
    assert _task_post_routes() == expected | _COMPARE_ROUTES


def test_the_routes_cover_the_five_tasks_and_no_other() -> None:
    by_config = {
        ExperimentConfig: CLASSIFICATION,
        RegressionConfig: REGRESSION,
        SegmentationConfig: SEGMENTATION,
        AnomalyConfig: ANOMALY,
        DetectionConfig: DETECTION,
    }
    assert set(strategy_routes._RUNNERS) == set(by_config)
    assert set(SELFTEST_TASKS) == {*TASKS, "custom"}


def test_every_classification_block_is_placed() -> None:
    blocks = set(get_args(ExperimentConfig.model_fields["block"].annotation))
    placed = {b for group in _CLASSIFICATION_BLOCK.values() for b in group}
    assert blocks == placed | _OTHER_BLOCKS
    assert not placed & _OTHER_BLOCKS


# ── visionforge run ─────────────────────────────────────────────────────────

# The task each built-in task's config names in YAML.
_CLI_TASK = {
    CLASSIFICATION: "multiclass",
    REGRESSION: REGRESSION,
    SEGMENTATION: SEGMENTATION,
    ANOMALY: ANOMALY,
    DETECTION: DETECTION,
}
_SINGLE_BLOCK = {
    CLASSIFICATION: "ClassificationBlock",
    REGRESSION: "RegressionBlock",
    SEGMENTATION: "SegmentationBlock",
    ANOMALY: "AnomalyBlock",
    DETECTION: "DetectionBlock",
}
_BLOCK_CLASS = {
    "classification": "ClassificationBlock",
    "cross_validation": "CrossValidationBlock",
    "grid_search": "GridSearchBlock",
    "random_search": "RandomSearchBlock",
}
_ENVELOPE_KIND = {
    REPLICATES: "replicates",
    PAIRED: "replicated_comparison",
    SWEEP: "sweep",
    KFOLD: "cv",
}
# The single-seed model comparison (ADR-044): an envelope kind outside the
# five, and the architectures each task's comparison request names.
MODEL_COMPARISON_KIND = "model_comparison"
_ARCHITECTURES = {
    CLASSIFICATION: ["resnet18", "resnet34"],
    REGRESSION: ["resnet18", "resnet34"],
    SEGMENTATION: ["unet", "fcn_resnet50"],
    ANOMALY: ["autoencoder", "patchcore"],
    DETECTION: ["fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_resnet50_fpn"],
}
# The tasks whose comparison is a request and an envelope kind, not a block.
_COMPARE_TASKS = (REGRESSION, SEGMENTATION, ANOMALY, DETECTION)
# The orchestrator each envelope kind ends in, per task where it differs.
_ORCHESTRATORS: dict[str, tuple[str, str]] = {
    "replicates": ("visionforge.core.replicates", "run_replicates"),
    "replicated_comparison": (
        "visionforge.core.replicated_comparison",
        "run_replicated_comparison",
    ),
    "sweep": ("visionforge.core.sweep", "run_sweep"),
    "model_comparison": ("visionforge.core.comparison", "run_model_comparison"),
    "cv:regression": (
        "visionforge.blocks.regression_cv",
        "run_regression_cross_validation",
    ),
    "cv:segmentation": (
        "visionforge.blocks.segmentation_cv",
        "run_segmentation_cross_validation",
    ),
    "cv:detection": (
        "visionforge.blocks.detection_cv",
        "run_detection_cross_validation",
    ),
}


class _Reached(Exception):
    """Raised by an orchestrator stand-in: validation passed, training would start."""


@pytest.fixture
def orchestrators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every orchestrator `visionforge run` can reach raises ``_Reached`` with its name."""
    for key, (module, name) in _ORCHESTRATORS.items():

        def stand_in(*args: Any, _key: str = key, **kwargs: Any) -> Any:
            raise _Reached(_key)

        monkeypatch.setattr(importlib.import_module(module), name, stand_in)


def _cli_config(task: str, base: dict[str, Any]) -> dict[str, Any]:
    return {**base, "task": _CLI_TASK[task]}


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _run_main(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setenv("VISIONFORGE_LANG", "en")
    monkeypatch.setattr(sys, "argv", ["visionforge", "run", str(path)])
    # A copy of the context keeps the language the command binds from leaking.
    contextvars.copy_context().run(main_mod.main)


def _plain_runs(
    task: str, strategy: str, config: dict[str, Any]
) -> list[tuple[dict[str, Any], str]]:
    """``(plain YAML, block class)`` for a cell run without an envelope, else []."""
    if task == CLASSIFICATION and strategy in _CLASSIFICATION_BLOCK:
        return [
            (_block_config(config, block), _BLOCK_CLASS[block])
            for block in _CLASSIFICATION_BLOCK[strategy]
        ]
    if strategy == SINGLE:
        return [(config, _SINGLE_BLOCK[task])]
    return []


def _assert_envelope(
    task: str,
    strategy: str,
    cell: Cell,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    kind = _ENVELOPE_KIND[strategy]
    if cell.status == SUPPORTED:
        with pytest.raises(_Reached) as reached:
            _run_main(monkeypatch, path)
        expected = f"cv:{task}" if kind == "cv" else kind
        assert str(reached.value) == expected
        return
    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, path)
    assert exit_info.value.code == 2
    params = (
        {"task": task, "tasks": _CV_TASKS}
        if cell.message_key == "cli.cv_unavailable"
        else {}
    )
    assert message("en", cell.message_key, **params) in capsys.readouterr().err


@pytest.mark.parametrize(("task", "strategy"), _CELLS)
@pytest.mark.usefixtures("orchestrators")
def test_visionforge_run_answers_each_cell_as_the_matrix_says(
    task: str,
    strategy: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cell = MATRIX[task][strategy]
    config = _cli_config(task, base_configs[task])
    plain = _plain_runs(task, strategy, config)
    if plain:
        # A plain YAML: the command runs the block `build_task_block` returns.
        assert cell.status == SUPPORTED
        for raw, name in plain:
            _, block = main_mod.build_task_block(_write(tmp_path, raw))
            assert type(block).__name__ == name
        return
    path = _write(
        tmp_path,
        {
            "strategy": {"kind": _ENVELOPE_KIND[strategy], **_options(strategy)},
            "config": config,
        },
    )
    _assert_envelope(task, strategy, cell, path, monkeypatch, capsys)


@pytest.mark.parametrize(
    ("kind", "key"),
    [
        ("sweep", "cli.sweep_classification"),
        ("cv", "cli.cv_unavailable"),
        (MODEL_COMPARISON_KIND, "cli.model_comparison_classification"),
    ],
)
@pytest.mark.usefixtures("orchestrators")
def test_a_classification_envelope_points_to_its_block(
    kind: str,
    key: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Classification's sweep, K-fold and model comparison are blocks (ADR-184)."""
    options = {
        "sweep": _options(SWEEP),
        "cv": _options(KFOLD),
        MODEL_COMPARISON_KIND: {"model_names": _ARCHITECTURES[CLASSIFICATION]},
    }[kind]
    path = _write(
        tmp_path,
        {
            "strategy": {"kind": kind, **options},
            "config": _cli_config(CLASSIFICATION, base_configs[CLASSIFICATION]),
        },
    )
    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, path)
    assert exit_info.value.code == 2
    params = {"task": "multiclass", "tasks": _CV_TASKS} if kind == "cv" else {}
    assert message("en", key, **params) in capsys.readouterr().err


def test_every_envelope_kind_is_placed() -> None:
    """Each kind is a strategy of the matrix, or the model comparison below."""
    kinds = {*_ENVELOPE_KIND.values(), MODEL_COMPARISON_KIND}
    assert set(cli.STRATEGY_KINDS) == kinds
    assert set(cli._RUNNER_TASKS) == {"binary", *_CLI_TASK.values()}


# ── the single-seed model comparison (ADR-044) ──────────────────────────────
#
# Outside the five strategies of criterion 2, held to the same parity: each
# task's comparison is accepted by the GUI and reaches `run_model_comparison`
# from `visionforge run` (ADR-262). Classification runs it as the block
# `model_comparison` of a plain run on both surfaces.


def _comparison_block(base: dict[str, Any]) -> dict[str, Any]:
    """The classification config that runs the ``model_comparison`` block."""
    return {
        **base,
        "block": MODEL_COMPARISON_KIND,
        MODEL_COMPARISON_KIND: {"model_names": _ARCHITECTURES[CLASSIFICATION]},
    }


@pytest.mark.parametrize("task", TASKS)
def test_the_api_queues_the_model_comparison_of_each_task(
    task: str,
    base_configs: dict[str, dict[str, Any]],
    client: TestClient,
    submitted: list[tuple[str, str]],
) -> None:
    base = base_configs[task]
    if task == CLASSIFICATION:
        path, body, label = (
            "/api/experiment/run",
            _comparison_block(base),
            MODEL_COMPARISON_KIND,
        )
    else:
        path = f"/api/{task}/compare"
        body = {"config": base, "model_names": _ARCHITECTURES[task]}
        label = "comparison"
    resp = client.post(path, json=body, headers={"X-VF-Lang": "en"})
    assert resp.status_code == 200, resp.text
    assert submitted == [(task, label)]


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.usefixtures("orchestrators")
def test_visionforge_run_reaches_the_model_comparison_of_each_task(
    task: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _cli_config(task, base_configs[task])
    if task == CLASSIFICATION:
        _, block = main_mod.build_task_block(
            _write(tmp_path, _comparison_block(config))
        )
        assert type(block).__name__ == "ModelComparisonBlock"
        return
    path = _write(
        tmp_path,
        {
            "strategy": {
                "kind": MODEL_COMPARISON_KIND,
                "model_names": _ARCHITECTURES[task],
            },
            "config": config,
        },
    )
    with pytest.raises(_Reached) as reached:
        _run_main(monkeypatch, path)
    assert str(reached.value) == MODEL_COMPARISON_KIND


# A name the task does not accept, placed after valid ones so that checking
# one name per trial would already have trained the first.
_BAD_NAMES = ["not_a_model", "resnet9000"]


def _with_bad_names(task: str) -> list[str]:
    first, second = _ARCHITECTURES[task]
    return [first, _BAD_NAMES[0], second, _BAD_NAMES[1]]


@pytest.mark.parametrize("task", _COMPARE_TASKS)
def test_the_api_refuses_unknown_architectures_before_queuing(
    task: str,
    base_configs: dict[str, dict[str, Any]],
    client: TestClient,
    submitted: list[tuple[str, str]],
) -> None:
    resp = client.post(
        f"/api/{task}/compare",
        json={"config": base_configs[task], "model_names": _with_bad_names(task)},
        headers={"X-VF-Lang": "en"},
    )
    assert resp.status_code == 422, resp.text
    assert ", ".join(_BAD_NAMES) in resp.json()["detail"]
    assert submitted == []


@pytest.mark.parametrize("task", _COMPARE_TASKS)
@pytest.mark.usefixtures("orchestrators")
def test_visionforge_run_refuses_unknown_architectures_before_training(
    task: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write(
        tmp_path,
        {
            "strategy": {
                "kind": MODEL_COMPARISON_KIND,
                "model_names": _with_bad_names(task),
            },
            "config": _cli_config(task, base_configs[task]),
        },
    )
    # Exits 2 without reaching the orchestrator (which would raise _Reached).
    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, path)
    assert exit_info.value.code == 2
    assert ", ".join(_BAD_NAMES) in capsys.readouterr().err


# The model sources a task's config has besides `model.name`, which win over it
# (ADR-265): a comparison on top of one would train the same model N times.
_FIXED_SOURCES = [
    (REGRESSION, "custom_model"),
    (REGRESSION, "timm_model"),
    (SEGMENTATION, "custom_model"),
]


def _with_source(base: dict[str, Any], field: str) -> dict[str, Any]:
    return {**base, "model": {**base.get("model", {}), field: "mine"}}


@pytest.mark.parametrize(("task", "field"), _FIXED_SOURCES)
def test_the_api_refuses_a_fixed_model_source_before_queuing(
    task: str,
    field: str,
    base_configs: dict[str, dict[str, Any]],
    client: TestClient,
    submitted: list[tuple[str, str]],
) -> None:
    resp = client.post(
        f"/api/{task}/compare",
        json={
            "config": _with_source(base_configs[task], field),
            "model_names": _ARCHITECTURES[task],
        },
        headers={"X-VF-Lang": "en"},
    )
    assert resp.status_code == 422, resp.text
    assert f"model.{field}" in resp.json()["detail"]
    assert submitted == []


@pytest.mark.parametrize(("task", "field"), _FIXED_SOURCES)
@pytest.mark.usefixtures("orchestrators")
def test_visionforge_run_refuses_a_fixed_model_source_before_training(
    task: str,
    field: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write(
        tmp_path,
        {
            "strategy": {
                "kind": MODEL_COMPARISON_KIND,
                "model_names": _ARCHITECTURES[task],
            },
            "config": _cli_config(task, _with_source(base_configs[task], field)),
        },
    )
    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, path)
    assert exit_info.value.code == 2
    assert f"model.{field}" in capsys.readouterr().err


# The same fields under an axis or a variant that changes `model.name` (ADR-265).
_NAMED_AXES = [
    (task, strategy, field)
    for task, field in (
        (CLASSIFICATION, "custom_model"),
        (CLASSIFICATION, "timm_model"),
        *_FIXED_SOURCES,
    )
    for strategy in (SWEEP, PAIRED)
]


def _named_axis_requests(
    task: str, strategy: str, base: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    """The requests of the cell, with ``model.name`` as the axis they vary."""
    names = _ARCHITECTURES[task]
    if strategy == PAIRED:
        variants = {"baseline": {}, "other": {"model.name": names[1]}}
        body = {"config": base, "seeds": [1, 2], "variants": variants}
        return [(_gui_path(task, PAIRED), body)]
    if task != CLASSIFICATION:
        space = {"model.name": names}
        body = {"config": base, "mode": "grid", "search_space": space}
        return [(_gui_path(task, SWEEP), body)]
    grid = {"hyperparameters": {"model.name": names}}
    choice = {"type": "choice", "options": names}
    random_search = {"n_trials": 2, "search_space": {"model.name": choice}}
    return [
        (_gui_path(task, SWEEP), {**base, "block": block, block: section})
        for block, section in (("grid_search", grid), ("random_search", random_search))
    ]


@pytest.mark.parametrize(("task", "strategy", "field"), _NAMED_AXES)
def test_the_api_refuses_a_model_name_axis_over_a_fixed_source(
    task: str,
    strategy: str,
    field: str,
    base_configs: dict[str, dict[str, Any]],
    client: TestClient,
    submitted: list[tuple[str, str]],
) -> None:
    base = _with_source(base_configs[task], field)
    for path, body in _named_axis_requests(task, strategy, base):
        resp = client.post(path, json=body, headers={"X-VF-Lang": "en"})
        assert resp.status_code == 422, resp.text
        assert f"model.{field}" in resp.json()["detail"]
    assert submitted == []


@pytest.mark.parametrize(("task", "strategy", "field"), _NAMED_AXES)
@pytest.mark.usefixtures("orchestrators")
def test_visionforge_run_refuses_a_model_name_axis_over_a_fixed_source(
    task: str,
    strategy: str,
    field: str,
    base_configs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = _cli_config(task, _with_source(base_configs[task], field))
    for _, body in _named_axis_requests(task, strategy, base):
        if "config" not in body:
            # A classification search is a plain YAML: its block refuses it.
            path = _write(tmp_path, body)
            with pytest.raises(ValueError, match=rf"model\.{field}"):
                main_mod.build_task_block(path)
            continue
        options = {key: value for key, value in body.items() if key != "config"}
        strategy_of = {"kind": _ENVELOPE_KIND[strategy], **options}
        path = _write(tmp_path, {"strategy": strategy_of, "config": base})
        with pytest.raises(SystemExit) as exit_info:
            _run_main(monkeypatch, path)
        assert exit_info.value.code == 2
        assert f"model.{field}" in capsys.readouterr().err


# ── GUI panels ──────────────────────────────────────────────────────────────

_PANEL = {
    CLASSIFICATION: "ParamPanel",
    REGRESSION: "RegressionPanel",
    SEGMENTATION: "SegmentationPanel",
    ANOMALY: "AnomalyPanel",
    DETECTION: "DetectionPanel",
}
# Panel option value -> strategy of the matrix; None is outside the five.
_PANEL_VALUE: dict[str, str | None] = {
    "simple": SINGLE,
    "classification": SINGLE,
    "replicates": REPLICATES,
    "replicatedComparison": PAIRED,
    "sweep": SWEEP,
    "grid_search": SWEEP,
    "random_search": SWEEP,
    "cv": KFOLD,
    "cross_validation": KFOLD,
    "compare": None,
}
# The handler App.tsx must pass for a panel to submit a group strategy. A
# classification sweep or K-fold is a block of the plain run, with no handler.
_HANDLER = {
    REPLICATES: "onReplicates",
    PAIRED: "onReplicatedComparison",
    SWEEP: "onSweep",
    KFOLD: "onCv",
}


def panel_options(task: str) -> list[str]:
    """The option values the task panel passes to ``useOpenStrategies``."""
    source = (_FRONTEND / "components" / f"{_PANEL[task]}.tsx").read_text(
        encoding="utf-8"
    )
    call = re.search(
        r'useOpenStrategies(?:<[^>]*>)?\(\s*"(\w+)",\s*\[(.*?)\]\);', source, re.DOTALL
    )
    assert call is not None, f"no useOpenStrategies call in {_PANEL[task]}.tsx"
    assert call.group(1) == task
    constants = dict(re.findall(r'const ([A-Z_]+) = "(\w+)";', source))
    return [
        quoted or constants[name]
        for quoted, name in re.findall(r'value:\s*(?:"(\w+)"|([A-Z_]+))', call.group(2))
    ]


def _app_element(component: str) -> str:
    app = (_FRONTEND / "App.tsx").read_text(encoding="utf-8")
    element = re.search(rf"<{component}\n(.*?)\n\s*/>", app, re.DOTALL)
    assert element is not None, f"App.tsx does not render <{component}>"
    return element.group(1)


@pytest.mark.parametrize("task", TASKS)
def test_each_panel_offers_the_supported_cells(task: str) -> None:
    options = panel_options(task)
    unknown = sorted(set(options) - set(_PANEL_VALUE))
    assert not unknown, f"{_PANEL[task]} offers {unknown}: place them in the matrix"
    offered = {_PANEL_VALUE[v] for v in options} - {None}
    supported = {s for s in STRATEGIES if MATRIX[task][s].status == SUPPORTED}
    assert offered == supported


@pytest.mark.parametrize("task", TASKS)
def test_app_wires_a_handler_for_each_offered_group_strategy(task: str) -> None:
    props = _app_element(_PANEL[task])
    for strategy in STRATEGIES:
        if MATRIX[task][strategy].status != SUPPORTED or strategy not in _HANDLER:
            continue
        if task == CLASSIFICATION and strategy in _CLASSIFICATION_BLOCK:
            continue
        assert f"{_HANDLER[strategy]}=" in props, (task, strategy)


def test_the_panel_strategy_type_lists_no_other_value() -> None:
    source = (_FRONTEND / "components" / "ExperimentHeader.tsx").read_text(
        encoding="utf-8"
    )
    union = re.search(r"export type PanelStrategy =(.*?);", source, re.DOTALL)
    assert union is not None
    values = set(re.findall(r'"(\w+)"', union.group(1)))
    assert values <= set(_PANEL_VALUE)


# ── the published matrix ────────────────────────────────────────────────────

_DOC_WORD: dict[Status, str] = {
    SUPPORTED: "yes",
    REFUSED: "refused",
    ABSENT: "absent",
}


def _doc_rows() -> dict[str, list[str]]:
    text = _DOMAIN.read_text(encoding="utf-8")
    start = text.index("<!-- strategy-parity:start -->")
    end = text.index("<!-- strategy-parity:end -->")
    rows: dict[str, list[str]] = {}
    for line in text[start:end].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 1 + len(STRATEGIES) and cells[0] in TASKS:
            rows[cells[0]] = cells[1:]
    return rows


def test_domain_md_publishes_this_matrix() -> None:
    rows = _doc_rows()
    assert set(rows) == set(TASKS)
    for task in TASKS:
        for strategy, text in zip(STRATEGIES, rows[task], strict=True):
            cell = MATRIX[task][strategy]
            word = re.match(r"\w+", text)
            assert word is not None, (task, strategy, text)
            assert word.group() == _DOC_WORD[cell.status], (task, strategy, text)
            if cell.adr:
                assert cell.adr in text, (task, strategy, text)
