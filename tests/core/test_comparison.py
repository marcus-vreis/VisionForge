from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal

import pytest
import torch.nn as nn
from pydantic import BaseModel, Field, model_validator

from visionforge.core.comparison import (
    run_model_comparison,
    validate_model_names,
    validate_name_axis,
)
from visionforge.core.task_runner import RunResult
from visionforge.models.registry import clear_registry, register_model
from visionforge.models.regression_factory import RegressionModelFactory
from visionforge.utils.messages import tr
from visionforge.utils.regression_config import RegressionModelConfig


class _FakeConfig:
    """Stand-in config type whose model_validate just echoes the dict."""

    @classmethod
    def model_validate(cls, d: dict[str, Any]) -> dict[str, Any]:
        return d


class _FakeRunner:
    """Deterministic runner: maps an arch name to a fixed primary-metric value."""

    config_type = _FakeConfig

    def __init__(self, scores: dict[str, float], fail: set[str] | None = None) -> None:
        self._scores = scores
        self._fail = fail or set()
        self.seen: list[str] = []

    def run(self, cfg: dict[str, Any]) -> RunResult:
        arch = cfg["model"]["name"]
        self.seen.append(arch)
        if arch in self._fail:
            return RunResult(status="failed", error="boom")
        return RunResult(
            metrics={"r2": self._scores[arch]},
            status="success",
            training_time_s=1.0,
        )

    def metrics(self, result: RunResult) -> dict[str, float]:
        return result.metrics

    def primary_metric(self) -> str:
        return "r2"


_BASE: dict[str, Any] = {"name": "exp", "model": {"name": "resnet18"}}


class TestRunModelComparison:
    def test_ranks_successful_by_metric_descending(self) -> None:
        runner = _FakeRunner({"a": 0.3, "b": 0.9, "c": 0.6})
        trials = run_model_comparison(runner, _BASE, ["a", "b", "c"], "r2")
        assert [t.model_arch for t in trials] == ["b", "c", "a"]
        assert all(t.status == "success" for t in trials)

    def test_overrides_model_name_per_arch(self) -> None:
        runner = _FakeRunner({"a": 0.1, "b": 0.2})
        run_model_comparison(runner, _BASE, ["a", "b"], "r2")
        assert runner.seen == ["a", "b"]

    def test_failures_sort_last_and_keep_error(self) -> None:
        runner = _FakeRunner({"a": 0.5, "c": 0.8}, fail={"b"})
        trials = run_model_comparison(runner, _BASE, ["a", "b", "c"], "r2")
        assert [t.model_arch for t in trials] == ["c", "a", "b"]
        assert trials[-1].status == "failed"
        assert trials[-1].error == "boom"

    def test_missing_metric_sorts_as_zero(self) -> None:
        runner = _FakeRunner({"a": -0.2, "b": 0.4})
        # 'a' has a negative r2; it should rank below 'b' but above any failure.
        trials = run_model_comparison(runner, _BASE, ["a", "b"], "r2")
        assert [t.model_arch for t in trials] == ["b", "a"]

    def test_does_not_mutate_base_config(self) -> None:
        runner = _FakeRunner({"a": 0.1})
        base: dict[str, Any] = {"name": "exp", "model": {"name": "resnet18"}}
        run_model_comparison(runner, base, ["a"], "r2")
        assert base["model"]["name"] == "resnet18"


class _Model(BaseModel):
    name: Literal["a", "b", "c"] = "a"


class _Training(BaseModel):
    epochs: int = Field(default=1, ge=1)


class _TaskConfig(BaseModel):
    """A task config whose ``model.name`` accepts only a, b and c."""

    name: str = "exp"
    model: _Model = _Model()
    training: _Training = _Training()


class _StrictRunner(_FakeRunner):
    config_type = _TaskConfig  # type: ignore[assignment]

    def run(self, cfg: Any) -> RunResult:
        return super().run(cfg.model_dump())


_STRICT_BASE: dict[str, Any] = {"name": "exp", "model": {"name": "a"}}


class TestValidateModelNames:
    def test_accepts_names_the_task_config_accepts(self) -> None:
        validate_model_names(_TaskConfig, _STRICT_BASE, ["a", "b", "c"])

    def test_lists_every_invalid_name_in_request_order(self) -> None:
        with pytest.raises(ValueError, match="nope, zzz") as exc_info:
            validate_model_names(_TaskConfig, _STRICT_BASE, ["a", "nope", "b", "zzz"])
        # The task config's own reason, which names the accepted values.
        assert "nope: " in str(exc_info.value)
        assert "'c'" in str(exc_info.value)

    def test_a_repeated_invalid_name_is_listed_once(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            validate_model_names(_TaskConfig, _STRICT_BASE, ["nope", "a", "nope"])
        assert str(exc_info.value).count("nope") == 2  # the list and the reason

    def test_a_validator_reason_is_quoted_without_the_pydantic_prefix(self) -> None:
        class _Detector(BaseModel):
            name: str = "yolo"

            @model_validator(mode="after")
            def known(self) -> _Detector:
                if self.name != "yolo":
                    raise ValueError(f"'{self.name}' is not a detector")
                return self

        class _DetectionConfig(BaseModel):
            model: _Detector = _Detector()

        with pytest.raises(ValueError) as exc_info:
            validate_model_names(_DetectionConfig, {}, ["yolo", "rcnn"])
        assert str(exc_info.value).endswith("rcnn: 'rcnn' is not a detector")

    def test_an_error_outside_model_is_not_blamed_on_the_names(self) -> None:
        base = {**_STRICT_BASE, "training": {"epochs": 0}}
        validate_model_names(_TaskConfig, base, ["a", "b"])


class TestRunModelComparisonRefusesInvalidNames:
    def test_nothing_trains_when_a_later_name_is_invalid(self) -> None:
        runner = _StrictRunner({"a": 0.1, "b": 0.2})
        with pytest.raises(ValueError, match="nope"):
            run_model_comparison(runner, _STRICT_BASE, ["a", "b", "nope"], "r2")
        assert runner.seen == []

    def test_valid_names_still_train_in_order(self) -> None:
        runner = _StrictRunner({"a": 0.1, "b": 0.2})
        trials = run_model_comparison(runner, _STRICT_BASE, ["a", "b"], "r2")
        assert runner.seen == ["a", "b"]
        assert [t.model_arch for t in trials] == ["b", "a"]


class _RegressionModelOnly(BaseModel):
    """The slice of a regression config that decides which model a trial builds."""

    model: RegressionModelConfig = RegressionModelConfig()


class _BuildingRunner(_FakeRunner):
    """A runner whose trials build their model as the regression task does."""

    config_type = _RegressionModelOnly  # type: ignore[assignment]

    def run(self, cfg: Any) -> RunResult:
        RegressionModelFactory.create(cfg.model)
        return super().run(cfg.model_dump())


@pytest.fixture
def probe_builds() -> Iterator[list[int]]:
    """Register a custom model that records each build; clean the registry after."""
    builds: list[int] = []

    @register_model("probe_net")
    def _build(num_outputs: int) -> nn.Module:
        builds.append(num_outputs)
        return nn.Linear(2, num_outputs)

    yield builds
    clear_registry()


class TestComparisonRefusesAFixedModelSource:
    """`model.custom_model` / `model.timm_model` win over `model.name` (ADR-265)."""

    @pytest.mark.parametrize("field", ["custom_model", "timm_model"])
    def test_names_the_field_and_what_to_do(self, field: str) -> None:
        base = {**_STRICT_BASE, "model": {"name": "a", field: "mine"}}
        with pytest.raises(ValueError) as exc_info:
            validate_model_names(_TaskConfig, base, ["a", "b"])
        # The catalog text of the request's language, which names the field.
        assert str(exc_info.value) == tr(
            "compare.model_source_fixed", field=f"model.{field}"
        )
        assert f"model.{field}" in str(exc_info.value)

    @pytest.mark.parametrize("blank", ["", "   ", None])
    @pytest.mark.parametrize("field", ["custom_model", "timm_model"])
    def test_a_blank_source_means_not_set(self, field: str, blank: str | None) -> None:
        base = {**_STRICT_BASE, "model": {"name": "a", field: blank}}
        validate_model_names(_TaskConfig, base, ["a", "b"])

    def test_the_source_is_reported_before_the_names(self) -> None:
        base = {**_STRICT_BASE, "model": {"name": "a", "timm_model": "x"}}
        with pytest.raises(ValueError, match=r"model\.timm_model"):
            validate_model_names(_TaskConfig, base, ["a", "nope"])

    def test_without_the_fix_every_trial_would_build_one_model(
        self, probe_builds: list[int]
    ) -> None:
        base = {"model": {"name": "resnet18", "custom_model": "probe_net"}}
        runner = _BuildingRunner({"resnet18": 0.1, "resnet50": 0.2})
        with pytest.raises(ValueError, match=r"model\.custom_model"):
            run_model_comparison(runner, base, ["resnet18", "resnet50"], "r2")
        # Nothing trained and no model was built: the comparison was refused.
        assert runner.seen == []
        assert probe_builds == []


class TestNameAxisNeedsItsTrialsToReadTheName:
    """A search over `model.name` with the source fixed in some trial (ADR-265)."""

    @pytest.mark.parametrize("field", ["custom_model", "timm_model"])
    @pytest.mark.parametrize(
        "axis", [["a", "b"], {"type": "choice", "options": ["a", "b"]}]
    )
    def test_a_fixed_source_is_refused_by_name(self, field: str, axis: Any) -> None:
        base = {"model": {"name": "a", field: "mine"}}
        with pytest.raises(ValueError) as exc_info:
            validate_name_axis(base, {"model.name": axis})
        assert str(exc_info.value) == tr(
            "sweep.model_source_fixed", field=f"model.{field}"
        )

    @pytest.mark.parametrize("source", [None, "", "  "])
    def test_the_name_axis_alone_passes(self, source: str | None) -> None:
        base = {"model": {"name": "a", "timm_model": source}}
        validate_name_axis(base, {"model.name": ["a", "b"]})

    def test_other_axes_may_keep_the_source_or_vary_it(self) -> None:
        base = {"model": {"name": "a", "timm_model": "x"}}
        validate_name_axis(base, {"training.learning_rate": [0.1, 0.2]})
        validate_name_axis(base, {"model.timm_model": ["x", "y"]})

    def test_an_axis_that_empties_the_source_frees_the_name(self) -> None:
        base = {"model": {"name": "a", "timm_model": "x"}}
        space = {"model.timm_model": [None], "model.name": ["a", "b"]}
        validate_name_axis(base, space)

    def test_an_axis_that_fills_the_source_in_some_trial_is_refused(self) -> None:
        base = {"model": {"name": "a", "timm_model": None}}
        space = {"model.timm_model": [None, "x"], "model.name": ["a", "b"]}
        with pytest.raises(ValueError, match=r"model\.timm_model"):
            validate_name_axis(base, space)
