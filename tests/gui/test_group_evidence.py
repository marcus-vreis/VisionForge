"""The evidence report of a replicate group, from real run.json files on disk.

Each test writes seed runs under ``tmp_path``, aggregates them with
``aggregate_replicates`` and writes the group with ``write_run_group``, the same
code a replicate job runs, then renders the report. Every number checked comes
from the group's own ``run.json``: the report must show it, not a second
computation of it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.core.test_run_groups import _replicates_report
from visionforge.core.dataset_fingerprint import fingerprint_dataset
from visionforge.core.replicates import ReplicateTrial
from visionforge.core.run_groups import write_run_group
from visionforge.gui.api import routes
from visionforge.gui.api.group_evidence import (
    is_replicate_group,
    read_group_children,
    render_group_evidence_markdown,
)
from visionforge.gui.server_mode import READY, ROUTE_CLASSES, ServerMode, user_slug
from visionforge.utils.messages import using_lang

# The shape ``capture_environment`` records; written as data so no test probes
# the machine's GPU.
ENV: dict[str, str] = {
    "python": "3.13.1",
    "platform": "Windows-11",
    "torch": "2.7.1+cu128",
    "numpy": "2.2.0",
    "visionforge": "0.23.0",
    "cuda": "12.8",
    "gpu": "none",
}


def _dataset(root: Path, extra: str = "") -> dict[str, Any]:
    """A tiny folder dataset and its real fingerprint."""
    for split in ("train", "test"):
        folder = root / split / "a"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "x.png").write_bytes(b"\x89PNG" + extra.encode())
    return fingerprint_dataset(root).to_dict()


def _seed_run(
    models: Path,
    name: str,
    seed: int,
    *,
    fingerprint: dict[str, Any] | None,
    env: dict[str, str] | None = None,
) -> Path:
    """One finished seed as the trainers leave it, in a folder of its own."""
    run_dir = models / f"{name}_s{seed}" / f"20260101_000000_00000{seed}"
    run_dir.mkdir(parents=True)
    record: dict[str, Any] = {
        "id": f"{name}_s{seed}_{run_dir.name}",
        "experiment": f"{name}_s{seed}",
        "task": "regression",
        "status": "completed",
        "timestamp": "2026-01-01T00:00:00",
        "device_used": "cpu",
        "config": {"task": "regression", "training": {"seed": seed}},
        "metrics": {"total_epochs": 1},
    }
    if env is not None:
        record["environment"] = env
    if fingerprint is not None:
        record["dataset_fingerprint"] = fingerprint
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def _group(
    models: Path,
    metrics: dict[int, dict[str, float]],
    *,
    fingerprints: dict[int, dict[str, Any] | None],
    envs: dict[int, dict[str, str] | None] | None = None,
    failed: tuple[int, ...] = (),
) -> tuple[Path, dict[str, Any]]:
    """Write the seeds and their group; return the group folder and record."""
    trials = [
        ReplicateTrial(
            seed=seed,
            status="success",
            metrics=values,
            training_time_s=0.1,
            run_dir=str(
                _seed_run(
                    models,
                    "rep",
                    seed,
                    fingerprint=fingerprints.get(seed),
                    env=(envs or {}).get(seed, ENV),
                )
            ),
        )
        for seed, values in metrics.items()
    ]
    trials += [ReplicateTrial(seed=s, error="CUDA out of memory") for s in failed]
    seeds = [*metrics, *failed]
    run_dir = write_run_group(
        kind="replicates",
        group_id="rep_g1",
        name="rep",
        config={"name": "rep", "task": "regression"},
        report=_replicates_report(trials, seeds),
        report_json=Path("outputs/reports/x/1/replicates_summary.json"),
        models_dir=models,
    )
    data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return run_dir, data


def _render(run_dir: Path, data: dict[str, Any], models: Path) -> str:
    children = read_group_children(data, models, confine=True)
    return render_group_evidence_markdown(run_dir, data, children)


@pytest.fixture
def same_data(tmp_path: Path) -> dict[str, Any]:
    return _dataset(tmp_path / "ds")


THREE = {1: {"r2": 0.80}, 2: {"r2": 0.90}, 3: {"r2": 0.85}}


class TestReport:
    def test_states_the_groups_mean_and_interval_seeds_and_floor(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models, THREE, fingerprints=dict.fromkeys(THREE, same_data)
        )

        md = _render(run_dir, data, models)

        agg = data["group"]["aggregates"]["r2"]
        assert agg["ci95_clipped"] is False
        half = agg["ci95_high"] - agg["mean"]
        assert f"{agg['mean']:.4f} ± {half:.4f}" in md
        assert f"[{agg['ci95_low']:.4f}, {agg['ci95_high']:.4f}]" in md
        assert f"[{agg['boot95_low']:.4f}, {agg['boot95_high']:.4f}]" in md
        assert "rep: evidence report" in md
        assert "`rep_g1`" in md
        assert "Seeds used in the statistics (3):** 1, 2, 3" in md
        # Wilcoxon with 3 pairs cannot go under 2 / 2**3 = 0.25.
        assert "cannot return p below 0.2500" in md
        assert "The floor 0.2500 is above 0.05" in md
        assert "**Same dataset in all 3 replicates:**" in md
        assert same_data["digest"][:12] in md
        assert "Identical across the 3 replicates." in md
        assert "| torch | `2.7.1+cu128` |" in md
        assert "## Limits: what was not measured" in md
        assert "manifest method" in md
        assert "replicates_summary.json" in md

    def test_the_headline_metric_comes_first(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        metrics = {
            1: {"mae": 0.3, "r2": 0.8},
            2: {"mae": 0.2, "r2": 0.9},
        }
        run_dir, data = _group(
            models, metrics, fingerprints=dict.fromkeys(metrics, same_data)
        )

        md = _render(run_dir, data, models)

        assert md.index("| r2 |") < md.index("| mae |")

    def test_eight_seeds_lift_the_floor_under_alpha(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        metrics = {s: {"r2": 0.8 + s / 100} for s in range(1, 9)}
        run_dir, data = _group(
            models, metrics, fingerprints=dict.fromkeys(metrics, same_data)
        )

        md = _render(run_dir, data, models)

        assert f"cannot return p below {2.0**-7:.4f}" in md
        assert "above 0.05" not in md

    def test_a_single_seed_has_no_interval(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(models, {1: {"r2": 0.8}}, fingerprints={1: same_data})

        md = _render(run_dir, data, models)

        assert "| r2 | 1 | 0.8000 | — | — | — |" in md
        assert "A single seed has no spread and no interval." in md
        assert "fewer than two finished seeds" in md
        assert "cannot return p below 1.0000" in md

    def test_a_clipped_interval_is_marked_and_shows_no_plus_minus(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        metrics = {1: {"accuracy": 0.99}, 2: {"accuracy": 0.999}, 3: {"accuracy": 0.95}}
        run_dir, data = _group(
            models, metrics, fingerprints=dict.fromkeys(metrics, same_data)
        )
        agg = data["group"]["aggregates"]["accuracy"]
        assert agg["ci95_clipped"] is True

        md = _render(run_dir, data, models)

        row = next(line for line in md.splitlines() if line.startswith("| accuracy"))
        assert "±" not in row
        assert f"[{agg['ci95_low']:.4f}, {agg['ci95_high']:.4f}] †" in row
        assert "† t interval cut to the metric's domain" in md

    def test_a_failed_seed_is_named_and_counted_as_a_limit(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models,
            {1: {"r2": 0.8}, 2: {"r2": 0.9}},
            fingerprints={1: same_data, 2: same_data},
            failed=(3,),
        )

        md = _render(run_dir, data, models)

        assert "Seeds requested (3):** 1, 2, 3" in md
        assert "Seeds used in the statistics (2):** 1, 2" in md
        assert "Seed 3: failed, outside the statistics." in md
        assert "1 of 3 requested seeds did not finish" in md
        assert "**Same dataset in all 2 replicates:**" in md

    def test_a_non_finite_seed_is_reported(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        metrics = {1: {"r2": 0.8}, 2: {"r2": 0.9}, 3: {"r2": math.nan}}
        run_dir, data = _group(
            models, metrics, fingerprints=dict.fromkeys(metrics, same_data)
        )

        md = _render(run_dir, data, models)

        assert "| r2 | 2 |" in md
        assert "r2: 1 seed(s) reported NaN or infinity and were left out." in md

    def test_portuguese_when_the_language_is_bound(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models, THREE, fingerprints=dict.fromkeys(THREE, same_data)
        )

        with using_lang("pt"):
            md = _render(run_dir, data, models)

        assert "rep: relatório de evidência" in md
        assert "**Mesmo dataset nas 3 réplicas:**" in md
        assert "## Limites: o que não foi medido" in md

    def test_refuses_a_record_that_is_not_a_replicate_group(self) -> None:
        kfold = {"group": {"kind": "kfold", "children": []}}

        assert is_replicate_group(kfold) is False
        assert is_replicate_group({"metrics": {}}) is False
        with pytest.raises(ValueError, match="replicate group"):
            render_group_evidence_markdown(Path("x"), kfold, {})


class TestDataset:
    def test_a_seed_on_other_data_is_named(self, tmp_path: Path) -> None:
        models = tmp_path / "models"
        same = _dataset(tmp_path / "ds")
        other = _dataset(tmp_path / "ds2", extra="edited")
        assert same["digest"] != other["digest"]
        run_dir, data = _group(models, THREE, fingerprints={1: same, 2: same, 3: other})

        md = _render(run_dir, data, models)

        assert "**The dataset differs between replicates:**" in md
        assert "seeds 3 does not match seed 1's" in md

    def test_an_unreadable_seed_makes_it_uncheckable(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models, THREE, fingerprints=dict.fromkeys(THREE, same_data)
        )
        third = Path(data["group"]["children"][2]["run_dir"])
        (third / "run.json").write_text("{not json", encoding="utf-8")

        md = _render(run_dir, data, models)

        assert "**Whether the dataset is the same cannot be checked:**" in md
        assert "run.json unreadable for seeds 3" in md
        assert "run.json not read" in md
        assert "No environment recorded for seeds 3." in md
        assert "Identical across the 2 replicates." in md

    def test_a_seed_without_fingerprint_makes_it_uncheckable(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models, THREE, fingerprints={1: same_data, 2: same_data, 3: None}
        )

        md = _render(run_dir, data, models)

        assert "no fingerprint for seeds 3" in md
        assert "| 3 |" in md and "not recorded" in md

    def test_another_method_makes_it_uncheckable(self, tmp_path: Path) -> None:
        models = tmp_path / "models"
        manifest = _dataset(tmp_path / "ds")
        content = fingerprint_dataset(tmp_path / "ds", method="content").to_dict()
        run_dir, data = _group(
            models, THREE, fingerprints={1: manifest, 2: manifest, 3: content}
        )

        md = _render(run_dir, data, models)

        assert "a different method or encoding version for seeds 3" in md


class TestEnvironment:
    def test_a_differing_library_is_named_with_each_seeds_value(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        newer = {**ENV, "torch": "2.8.0+cu128"}
        run_dir, data = _group(
            models,
            THREE,
            fingerprints=dict.fromkeys(THREE, same_data),
            envs={1: ENV, 2: ENV, 3: newer},
        )

        md = _render(run_dir, data, models)

        assert "Differs between replicates in: torch." in md
        assert (
            "| torch | seed 1: `2.7.1+cu128`; seed 2: `2.7.1+cu128`; "
            "seed 3: `2.8.0+cu128` |"
        ) in md

    def test_falls_back_to_the_groups_copy_when_no_seed_is_readable(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models, THREE, fingerprints=dict.fromkeys(THREE, same_data)
        )
        assert data["environment"] == ENV

        md = render_group_evidence_markdown(run_dir, data, {})

        assert "the environment below is the one the group copied" in md
        assert "| torch | `2.7.1+cu128` |" in md

    def test_no_environment_anywhere_says_none_recorded(
        self, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        models = tmp_path / "models"
        run_dir, data = _group(
            models,
            THREE,
            fingerprints=dict.fromkeys(THREE, same_data),
            envs=dict.fromkeys(THREE),
        )
        assert "environment" not in data

        md = _render(run_dir, data, models)

        env_section = md.split("## Environment", 1)[1].split("## Limits", 1)[0]
        assert "_(none recorded)_" in env_section


class TestReadChildren:
    def _record(self, run_dir: Path) -> dict[str, Any]:
        return {
            "group": {
                "kind": "replicates",
                "children": [
                    {"run_id": run_dir.name, "run_dir": str(run_dir)},
                    {"run_id": None, "run_dir": None},
                ],
            }
        }

    def test_a_child_outside_the_models_folder_is_not_read(
        self, tmp_path: Path
    ) -> None:
        outside = _seed_run(tmp_path / "elsewhere", "rep", 1, fingerprint=None)

        for confine in (True, False):
            children = read_group_children(
                self._record(outside), tmp_path / "models", confine=confine
            )
            assert children == {str(outside): None}

    def test_a_child_inside_is_read_whole(self, tmp_path: Path) -> None:
        models = tmp_path / "models"
        inside = _seed_run(models, "rep", 1, fingerprint=None)

        children = read_group_children(self._record(inside), models, confine=True)

        record = children[str(inside)]
        assert record is not None
        assert record["experiment"] == "rep_s1"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from visionforge.gui.server import app

    monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
    yield TestClient(app, raise_server_exceptions=True)


class TestRoute:
    def test_serves_the_report_as_a_markdown_download(
        self, client: TestClient, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        _group(tmp_path / "models", THREE, fingerprints=dict.fromkeys(THREE, same_data))

        resp = client.get("/api/runs/rep_g1/evidence_md")

        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/markdown")
        assert (
            'filename="rep_rep_g1_evidence.md"' in resp.headers["content-disposition"]
        )
        assert "**Same dataset in all 3 replicates:**" in resp.text

    def test_a_name_outside_latin_1_still_downloads(
        self, client: TestClient, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        _group(tmp_path / "models", THREE, fingerprints=dict.fromkeys(THREE, same_data))
        [group] = (tmp_path / "models").rglob("rep_g1/run.json")
        record = json.loads(group.read_text(encoding="utf-8"))
        record["experiment"] = "葉の分類"
        group.write_text(json.dumps(record), encoding="utf-8")

        resp = client.get("/api/runs/rep_g1/evidence_md")

        assert resp.status_code == 200, resp.text
        assert (
            'filename="_____rep_g1_evidence.md"' in resp.headers["content-disposition"]
        )

    def test_follows_the_page_language(
        self, client: TestClient, tmp_path: Path, same_data: dict[str, Any]
    ) -> None:
        _group(tmp_path / "models", THREE, fingerprints=dict.fromkeys(THREE, same_data))

        resp = client.get("/api/runs/rep_g1/evidence_md", headers={"X-VF-Lang": "pt"})

        assert "rep: relatório de evidência" in resp.text

    def test_a_single_run_is_refused(self, client: TestClient, tmp_path: Path) -> None:
        single = _seed_run(tmp_path / "models", "rep", 1, fingerprint=None)

        resp = client.get(
            f"/api/runs/{single.name}/evidence_md", headers={"X-VF-Lang": "en"}
        )

        assert resp.status_code == 400
        assert "not a replicate group" in resp.json()["detail"]

    def test_an_unknown_run_is_404(self, client: TestClient) -> None:
        assert client.get("/api/runs/missing/evidence_md").status_code == 404


PROXY = "10.0.0.5"
ANA = {"X-Forwarded-User": "ana@lab.org"}
BIA = {"X-Forwarded-User": "bia@lab.org"}


class TestServerMode:
    def test_the_route_is_an_owner_route_that_was_read(self) -> None:
        key = "GET /api/runs/{run_id}/evidence_md"
        assert ROUTE_CLASSES[key] == "owner"
        assert key in READY

    def test_only_the_owner_gets_the_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        same_data: dict[str, Any],
    ) -> None:
        from visionforge.gui.server import app

        monkeypatch.setattr(routes, "_PROFILES_DIR", tmp_path / "profiles")
        monkeypatch.setattr(routes, "_MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(
            app.state,
            "server_mode",
            ServerMode.from_options(enabled=True, trusted_proxies=[PROXY]),
            raising=False,
        )
        client = TestClient(app, base_url="http://localhost", client=(PROXY, 50000))
        client.get("/api/session", headers=ANA)
        client.get("/api/session", headers=BIA)
        models = tmp_path / "profiles" / user_slug("ana@lab.org") / "models"
        _group(models, THREE, fingerprints=dict.fromkeys(THREE, same_data))

        mine = client.get("/api/runs/rep_g1/evidence_md", headers=ANA)

        assert mine.status_code == 200, mine.text
        assert "**Same dataset in all 3 replicates:**" in mine.text
        assert (
            client.get("/api/runs/rep_g1/evidence_md", headers=BIA).status_code == 404
        )
