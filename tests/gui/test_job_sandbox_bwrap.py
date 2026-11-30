"""A job's child inside the reference bubblewrap sandbox (ADR-254). Linux.

``test_job_wrapper`` checks what the server hands a wrapper, with a Python
script standing in for it. Here the wrapper is ``deploy/server/job-sandbox-bwrap.sh``
itself: what a job can and cannot reach inside it, a stop through it, and a real
training (``slow``) with the Python environment bound read-only.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import pytest

import visionforge
import visionforge.gui.api.execution as execution
from visionforge.core.cancellation import CancellationToken
from visionforge.gui.api.dataset_scope import DatasetScope
from visionforge.gui.api.job_process import ChildJob, child_spec
from visionforge.gui.api.job_wrapper import WRAPPER_ENV, JobFolders, job_folders
from visionforge.gui.api.profiles import Profile
from visionforge.gui.api.run_queue import QueuedJob
from visionforge.gui.api.sample_dataset import create_sample_dataset
from visionforge.gui.api.submission import job_folders_for
from visionforge.utils.config import ExperimentConfig

SRC = Path(visionforge.__file__).resolve().parents[1]
SCRIPT = SRC.parent / "deploy" / "server" / "job-sandbox-bwrap.sh"
BLOCK_MODULE = "vf_sandboxed_job_block"


def _bwrap_works() -> bool:
    """True where bubblewrap is installed and this user may make a sandbox."""
    if sys.platform != "linux" or shutil.which("bwrap") is None:
        return False
    probe = subprocess.run(
        ["bwrap", "--ro-bind", "/", "/", "true"], capture_output=True, check=False
    )
    return probe.returncode == 0


pytestmark = pytest.mark.skipif(
    not _bwrap_works(), reason="needs Linux with a usable bubblewrap"
)

_BLOCK = textwrap.dedent(
    """
    import os
    import time

    from pydantic import BaseModel


    class Config(BaseModel):
        name: str = "sandboxed"
        look: list[str] = []
        write: list[str] = []
        epochs: int = 1
        pause: float = 0.0


    def _writes(folder):
        try:
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "written.txt"), "w") as out:
                out.write("x")
        except OSError:
            return False
        return True


    class Block:
        def setup(self, config):
            self.config = config
            self._progress_callback = None
            self._cancel_token = None
            self._resume_dir = None
            self._train_result = None
            self._report = {}

        def run(self):
            epoch = 0
            while epoch < self.config.epochs and not self._cancel_token.cancelled:
                epoch += 1
                self._progress_callback({"type": "epoch_end", "epoch": epoch})
                time.sleep(self.config.pause)
            self._report = {
                "train": {"run_dir": os.getcwd(), "epochs": epoch},
                "there": {path: os.path.exists(path) for path in self.config.look},
                "wrote": {path: _writes(path) for path in self.config.write},
                "pid": os.getpid(),
            }

        def report(self):
            return self._report
    """
)


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The reference script is the wrapper; the stand-in block, importable in it."""
    folder = tmp_path / "block module"
    folder.mkdir()
    (folder / f"{BLOCK_MODULE}.py").write_text(_BLOCK, encoding="utf-8")
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(SRC), str(folder)]))
    # What an operator lists: the environment VisionForge is installed in (and
    # the interpreter it was made from), its source, and here the block's folder.
    read_only = dict.fromkeys([sys.prefix, sys.base_prefix, str(SRC), str(folder)])
    words = [f'"{SCRIPT}"', *(f'--ro "{path}"' for path in read_only)]
    monkeypatch.setenv(WRAPPER_ENV, " ".join(words))
    sys.modules.pop(BLOCK_MODULE, None)
    return __import__(BLOCK_MODULE)


def _run(block: Any, **config: Any) -> Any:
    spec = child_spec(block.Block, block.Config(**config), None, report_section="train")
    return ChildJob(spec, lambda _event: None, CancellationToken()).supervise()


def test_a_job_reaches_its_own_folders_and_nothing_else_of_the_disk(
    sandbox: Any, tmp_path: Path
) -> None:
    config = tmp_path / "config"
    other = tmp_path / "profiles" / "bruno" / "models"
    runs = tmp_path / "profiles" / "ana" / "models"
    reports = tmp_path / "profiles" / "ana" / "reports"
    data = tmp_path / "datasets"
    for folder in (config, other, data):
        folder.mkdir(parents=True)
    (config / "token").write_text("secret", encoding="utf-8")

    with job_folders(JobFolders(write=(runs, reports), read=(data,))):
        outcome = _run(
            sandbox,
            look=[str(config / "token"), str(other), str(data)],
            write=[str(runs / "run_1"), str(reports), str(data), str(other)],
        )

    assert outcome.status == "completed", outcome.error
    assert outcome.report["there"] == {
        str(config / "token"): False,
        str(other): False,
        str(data): True,
    }
    assert outcome.report["wrote"] == {
        str(runs / "run_1"): True,
        str(reports): True,
        str(data): False,
        # Not there inside, so the job made a folder of that name in its own
        # sandbox; nothing reached the other person's.
        str(other): True,
    }
    # What the job wrote is on the server's disk; the rest was never touched.
    assert (runs / "run_1" / "written.txt").is_file()
    assert (reports / "written.txt").is_file()
    assert not (data / "written.txt").exists()
    assert not (other / "written.txt").exists()
    # A process namespace of its own: the job is one of the first processes in it.
    assert outcome.report["pid"] < 10


def test_a_stop_reaches_the_job_inside_the_sandbox(sandbox: Any) -> None:
    token = CancellationToken()
    spec = child_spec(
        sandbox.Block,
        sandbox.Config(epochs=500, pause=0.05),
        None,
        report_section="train",
    )
    first = threading.Event()
    job = ChildJob(spec, lambda _event: first.set(), token)
    result: list[Any] = []
    worker = threading.Thread(target=lambda: result.append(job.supervise()))
    worker.start()
    assert first.wait(60)
    token.cancel()
    worker.join(60)
    (outcome,) = result
    assert outcome.status == "completed", outcome.error
    assert outcome.report["train"]["epochs"] < 500


def _begin(run_id: str) -> execution.JobState:
    async def _nothing() -> None:
        return None

    job = QueuedJob(
        run_id=run_id,
        label=run_id,
        task="classification",
        strategy="simple",
        start=_nothing,
        isolated=True,
    )
    execution._begin_job(job)
    return execution._job_state(run_id)


ROOT = Path("outputs") / "profiles" / "ana"


def _train_as_ana(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str, **sections: Any
) -> execution.JobState:
    """A real classification job of the profile ``ana``, started as a server starts it."""
    monkeypatch.setattr(execution, "_JOB_STATES", {})
    monkeypatch.setattr(execution, "_latest_run_id", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    ana = Profile(slug="ana", name="Ana", models_dir=ROOT / "models", root=ROOT)
    shared = tmp_path / "shared"
    sample = create_sample_dataset(shared, "classification")
    scope = DatasetScope(readable=(shared,), owner="ana", own=shared)
    config = ana.scope_model(
        ExperimentConfig.model_validate(
            {
                "name": run_id,
                "model": {
                    "name": "resnet18",
                    "num_classes": len(sample.classes) or 2,
                    "pretrained": False,
                },
                "training": {"epochs": 2, "batch_size": 4},
                "data": {
                    "base_dir": sample.path,
                    "num_workers": 0,
                    "pin_memory": False,
                    "transforms": {"image_size": 32},
                },
                "device": {"kind": "cpu"},
                **sections,
            }
        )
    )
    state = _begin(run_id)

    async def scenario() -> None:
        with job_folders(job_folders_for(ana, scope)):
            await asyncio.wait_for(execution._execute_experiment(config, run_id), 600)

    asyncio.run(scenario())
    return state


@pytest.mark.slow
def test_a_real_classification_trains_inside_the_sandbox(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Torch from a read-only environment, the person's folders as the server names them."""
    state = _train_as_ana(tmp_path, monkeypatch, "sandboxed_1")

    assert state.run["status"] == "completed", state.run["error"]
    run_dir = Path(state.run["run_dir"])
    assert run_dir.is_relative_to(tmp_path / ROOT / "models")
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed"
    assert record["metrics"]


@pytest.mark.slow
def test_a_real_k_fold_leaves_its_summary_on_the_servers_disk(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job of several models writes under ``reports`` too, not only under ``models``."""
    state = _train_as_ana(
        tmp_path,
        monkeypatch,
        "sandboxed_kfold",
        block="cross_validation",
        cross_validation={"n_folds": 2},
    )

    assert state.run["status"] == "completed", state.run["error"]
    summaries = list((tmp_path / ROOT / "reports").rglob("cv_summary.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text(encoding="utf-8"))["n_folds"] == 2


_TASK = """
from visionforge.tasks import BaseTaskConfig, TaskSpec, register_task


@register_task(
    key="leaf",
    label="Leaf",
    accent="#3a9e5f",
    metrics={"acc": "higher"},
    primary_metric="acc",
)
class Leaf(TaskSpec[BaseTaskConfig]):
    Config = BaseTaskConfig
"""


def test_a_persons_task_file_is_imported_inside_the_sandbox(
    sandbox: Any, tmp_path: Path
) -> None:
    """ADR-255: the code a person brings sees its own folder and no secret."""
    from visionforge.gui.api.user_task_routes import inspect
    from visionforge.gui.api.user_task_store import write_source

    root = tmp_path / "profiles" / "ana"
    secret = tmp_path / "config" / "token"
    secret.parent.mkdir()
    secret.write_text("secret", encoding="utf-8")
    other = tmp_path / "profiles" / "bruno"
    other.mkdir(parents=True)
    write_source(root, "leaf", _TASK)
    peek = f"import os\nraise RuntimeError([os.path.exists(p) for p in {[str(secret), str(other), str(root / 'tasks')]!r}])\n"
    write_source(root, "peek", peek)

    tasks, errors = asyncio.run(inspect(root))

    assert errors == {"peek.py": "RuntimeError: [False, False, True]"}
    assert [task.key for task in tasks] == ["leaf"]
    # Read-only inside: the import left nothing in the person's folder.
    assert sorted(p.name for p in (root / "tasks").iterdir()) == ["leaf.py", "peek.py"]


@pytest.mark.slow
def test_a_persons_task_trains_inside_the_sandbox(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-255: the scaffold's task, imported, validated and trained in there."""
    from visionforge.gui.api.user_task_routes import inspect
    from visionforge.gui.api.user_task_runs import (
        OWN_RUNS,
        execute_user_task,
        own_code_folders,
        own_code_outputs,
    )
    from visionforge.gui.api.user_task_store import write_source
    from visionforge.tasks.scaffold import scaffold_task

    monkeypatch.setattr(execution, "_JOB_STATES", {})
    monkeypatch.setattr(execution, "_latest_run_id", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "profiles" / "ana"
    datasets = root / "datasets"
    datasets.mkdir(parents=True)
    trusted = root / "models" / "classification"
    trusted.mkdir(parents=True)
    scaffold = scaffold_task("leafdemo", directory=tmp_path / "scaffold")
    write_source(root, "leafdemo", scaffold.read_text(encoding="utf-8"))
    (task,), errors = asyncio.run(inspect(root))
    assert errors == {}
    config = {
        "name": "demo",
        "data": {"base_dir": str(datasets), "num_workers": 0},
        "training": {"epochs": 2, "batch_size": 16},
        "device": {"kind": "cpu"},
        "n_samples": 32,
        "output": own_code_outputs(root),
    }
    scope = DatasetScope(readable=(datasets,), owner="ana", own=datasets)
    state = _begin("own_1")

    async def scenario() -> None:
        with job_folders(own_code_folders(root, scope)):
            await asyncio.wait_for(execute_user_task(root, task, config, "own_1"), 600)

    asyncio.run(scenario())

    assert state.run["status"] == "completed", state.run["error"]
    run_dir = Path(state.run["run_dir"])
    assert run_dir.is_relative_to(root / "models" / OWN_RUNS)
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed"
    assert (run_dir / "best_model.pth").is_file()
    # The runs of the built-in tasks were not there for it to write into.
    assert list(trusted.iterdir()) == []


@pytest.mark.slow
def test_a_persons_tasks_replicates_run_whole_inside_the_sandbox(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-255: the seeds, the summary and the History group, all written in there."""
    from visionforge.gui.api.schemas import ReplicatesRequest
    from visionforge.gui.api.user_task_routes import inspect
    from visionforge.gui.api.user_task_runs import (
        OWN_RUNS,
        own_code_config,
        own_code_folders,
    )
    from visionforge.gui.api.user_task_store import write_source
    from visionforge.gui.api.user_task_strategies import execute_user_strategy
    from visionforge.tasks.scaffold import scaffold_task

    monkeypatch.setattr(execution, "_JOB_STATES", {})
    monkeypatch.setattr(execution, "_latest_run_id", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "profiles" / "ana"
    datasets = root / "datasets"
    datasets.mkdir(parents=True)
    trusted = root / "models" / "classification"
    trusted.mkdir(parents=True)
    scaffold = scaffold_task("leafdemo", directory=tmp_path / "scaffold")
    write_source(root, "leafdemo", scaffold.read_text(encoding="utf-8"))
    (task,), errors = asyncio.run(inspect(root))
    assert errors == {}
    raw = {
        "name": "demo",
        "data": {"base_dir": str(datasets), "num_workers": 0},
        "training": {"epochs": 2, "batch_size": 16},
        "device": {"kind": "cpu"},
        "n_samples": 32,
    }
    req = ReplicatesRequest(config=raw, seeds=[1, 2])
    request = req.model_dump(exclude={"config"})
    request["metric"] = req.metric or task.primary_metric
    scope = DatasetScope(readable=(datasets,), owner="ana", own=datasets)
    state = _begin("own_reps_1")

    async def scenario() -> None:
        with job_folders(own_code_folders(root, scope)):
            await asyncio.wait_for(
                execute_user_strategy(
                    root,
                    task,
                    "replicates",
                    own_code_config(root, raw),
                    request,
                    "own_reps_1",
                ),
                900,
            )

    asyncio.run(scenario())

    assert state.run["status"] == "completed", state.run["error"]
    report = state.run["report"]
    own_runs = root / "models" / OWN_RUNS
    run_dirs = [Path(row["run_dir"]) for row in report["trials"]]
    assert len(run_dirs) == 2
    for run_dir in run_dirs:
        assert run_dir.is_relative_to(own_runs)
        assert (run_dir / "run.json").is_file()
    assert Path(report["report_dir"]).is_relative_to(root / "own_code" / "reports")
    assert any(Path(report["report_dir"]).iterdir())
    # The runs of the built-in tasks were not there for it to write into.
    assert list(trusted.iterdir()) == []


def _run_strategy_inside(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    req: Any,
    run_id: str,
) -> tuple[Path, execution.JobState]:
    """Run ``req`` of the scaffold's task through the sandbox; the root and the job."""
    from visionforge.gui.api.user_task_routes import inspect
    from visionforge.gui.api.user_task_runs import own_code_config, own_code_folders
    from visionforge.gui.api.user_task_store import write_source
    from visionforge.gui.api.user_task_strategies import execute_user_strategy
    from visionforge.tasks.scaffold import scaffold_task

    monkeypatch.setattr(execution, "_JOB_STATES", {})
    monkeypatch.setattr(execution, "_latest_run_id", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "profiles" / "ana"
    datasets = root / "datasets"
    datasets.mkdir(parents=True)
    (root / "models" / "classification").mkdir(parents=True)
    scaffold = scaffold_task("leafdemo", directory=tmp_path / "scaffold")
    write_source(root, "leafdemo", scaffold.read_text(encoding="utf-8"))
    (task,), errors = asyncio.run(inspect(root))
    assert errors == {}
    req.config = {
        "name": "demo",
        "data": {"base_dir": str(datasets), "num_workers": 0},
        "training": {"epochs": 2, "batch_size": 16},
        "device": {"kind": "cpu"},
        "n_samples": 32,
    }
    request = req.model_dump(exclude={"config"})
    request["metric"] = req.metric or task.primary_metric
    scope = DatasetScope(readable=(datasets,), owner="ana", own=datasets)
    state = _begin(run_id)

    async def scenario() -> None:
        with job_folders(own_code_folders(root, scope)):
            await asyncio.wait_for(
                execute_user_strategy(
                    root,
                    task,
                    strategy,  # type: ignore[arg-type]
                    own_code_config(root, req.config),
                    request,
                    run_id,
                ),
                900,
            )

    asyncio.run(scenario())
    return root, state


def _assert_written_in_own_folders(
    root: Path, state: execution.JobState, run_dirs: list[Path]
) -> None:
    """The job completed and wrote only the person's own-code runs and reports."""
    from visionforge.gui.api.user_task_runs import OWN_RUNS

    assert state.run["status"] == "completed", state.run["error"]
    own_runs = root / "models" / OWN_RUNS
    for run_dir in run_dirs:
        assert run_dir.is_relative_to(own_runs)
        assert (run_dir / "run.json").is_file()
    reports = Path(state.run["report"]["report_dir"])
    assert reports.is_relative_to(root / OWN_RUNS / "reports")
    assert any(reports.iterdir())
    # The runs of the built-in tasks were not there for it to write into.
    assert list((root / "models" / "classification").iterdir()) == []


@pytest.mark.slow
def test_a_persons_tasks_sweep_runs_whole_inside_the_sandbox(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-255: a two-point grid, its ranking and its summary, all written in there."""
    from visionforge.gui.api.schemas import SweepRequest

    req = SweepRequest(
        config={}, search_space={"training.learning_rate": [0.01, 0.001]}
    )

    root, state = _run_strategy_inside(
        tmp_path, monkeypatch, "sweep", req, "own_sweep_1"
    )

    report = state.run["report"]
    assert report["total_trials"] == report["planned_trials"] == 2
    assert report["best_trial"] is not None
    _assert_written_in_own_folders(
        root, state, [Path(row["run_dir"]) for row in report["trials"]]
    )


@pytest.mark.slow
def test_a_persons_tasks_replicated_comparison_runs_whole_inside_the_sandbox(
    sandbox: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-255: two variants over two seeds, paired and summarised in there."""
    from visionforge.gui.api.schemas import ReplicatedComparisonRequest

    req = ReplicatedComparisonRequest(
        config={},
        variants={"base": {}, "slow": {"training.learning_rate": 0.0001}},
        seeds=[1, 2],
    )

    root, state = _run_strategy_inside(
        tmp_path, monkeypatch, "replicated-comparison", req, "own_cmp_1"
    )

    report = state.run["report"]
    assert set(report["variants"]) == {"base", "slow"}
    assert len(report["comparisons"]) == 1
    rows = [t for v in report["variants"].values() for t in v["trials"]]
    assert len(rows) == 4
    _assert_written_in_own_folders(root, state, [Path(t["run_dir"]) for t in rows])
