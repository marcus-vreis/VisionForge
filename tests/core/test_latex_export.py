"""LaTeX output is a deliverable, not a debug dump: these pin the exact
structure a paper depends on (booktabs rules, escaping, dispatch) so a
regression shows up here rather than in someone's manuscript.
"""

from __future__ import annotations

from typing import Any

import pytest

from visionforge.core.latex_export import (
    comparison_to_latex,
    cv_to_latex,
    escape,
    model_comparison_to_latex,
    replicates_to_latex,
    report_to_latex,
    sweep_to_latex,
)


def _replicates_report() -> dict[str, Any]:
    return {
        "metric": "r2",
        "seeds": [42, 43, 44],
        "total_replicates": 3,
        "successful_replicates": 3,
        "aggregates": {
            "r2": {
                "n": 3,
                "mean": 0.9123,
                "std": 0.0134,
                "ci95_low": 0.8790,
                "ci95_high": 0.9456,
                "boot95_low": 0.8901,
                "boot95_high": 0.9301,
            },
            "test_mae": {
                "n": 3,
                "mean": 0.2500,
                "std": 0.0100,
                "ci95_low": 0.2252,
                "ci95_high": 0.2748,
                "boot95_low": 0.2300,
                "boot95_high": 0.2690,
            },
        },
        "headline": {"mean": 0.9123},
    }


class TestEscaping:
    def test_metric_underscores_do_not_become_subscripts(self) -> None:
        assert escape("test_mae") == r"test\_mae"

    def test_percent_and_ampersand_are_escaped(self) -> None:
        assert escape("50% A&B") == r"50\% A\&B"

    def test_backslash_does_not_escape_its_own_replacement(self) -> None:
        # Naive ordering yields \textbackslash\{\} — broken input.
        assert escape("a\\b") == r"a\textbackslash{}b"


class TestReplicatesTable:
    def test_structure_is_a_valid_booktabs_table(self) -> None:
        tex = replicates_to_latex(_replicates_report(), experiment="reg_001")
        assert tex.count(r"\begin{table}") == 1
        assert tex.count(r"\end{table}") == 1
        for rule in (r"\toprule", r"\midrule", r"\bottomrule"):
            assert rule in tex
        assert r"\begin{tabular}{lrrcc}" in tex

    def test_reports_both_intervals_per_metric(self) -> None:
        tex = replicates_to_latex(_replicates_report())
        assert r"95\% CI (t)" in tex
        assert r"95\% CI (bootstrap)" in tex
        assert "[0.8790, 0.9456]" in tex  # t
        assert "[0.8901, 0.9301]" in tex  # bootstrap

    def test_marks_the_headline_metric(self) -> None:
        tex = replicates_to_latex(_replicates_report())
        r2_row = next(
            line for line in tex.splitlines() if line.strip().startswith("r2")
        )
        assert r"$\star$" in r2_row
        mae_row = next(
            line for line in tex.splitlines() if "test" in line and "&" in line
        )
        assert r"$\star$" not in mae_row

    def test_names_the_seeds_so_the_table_is_reproducible(self) -> None:
        assert "42, 43, 44" in replicates_to_latex(_replicates_report())

    def test_missing_bootstrap_renders_as_a_dash_not_none(self) -> None:
        report = _replicates_report()
        report["aggregates"]["r2"]["boot95_low"] = None
        report["aggregates"]["r2"]["boot95_high"] = None
        tex = replicates_to_latex(report)
        assert "None" not in tex
        assert "[---, ---]" in tex


class TestSweepTable:
    def _report(self) -> dict[str, Any]:
        return {
            "mode": "grid",
            "metric": "accuracy",
            "total_trials": 3,
            "best_trial": {"trial_index": 0},
            "trials": [
                {
                    "status": "success",
                    "overrides": {"training.learning_rate": 0.001},
                    "metrics": {"accuracy": 0.93},
                    "training_time_s": 12.5,
                },
                {
                    "status": "success",
                    "overrides": {"training.learning_rate": 0.01},
                    "metrics": {"accuracy": 0.88},
                    "training_time_s": 12.1,
                },
                {"status": "failed", "overrides": {}, "metrics": {}},
            ],
        }

    def test_lists_only_successful_trials_in_rank_order(self) -> None:
        tex = sweep_to_latex(self._report())
        rows = [
            line for line in tex.splitlines() if line.strip().startswith(("1 &", "2 &"))
        ]
        assert len(rows) == 2
        assert "0.9300" in rows[0]

    def test_column_per_searched_path_using_the_leaf_name(self) -> None:
        tex = sweep_to_latex(self._report())
        assert r"learning\_rate" in tex
        assert "training.learning" not in tex  # full dot-path would be noise

    def test_note_warns_that_one_run_per_config_is_seed_noise(self) -> None:
        assert "replicates" in sweep_to_latex(self._report())


class TestCvTable:
    def _report(self) -> dict[str, Any]:
        return {
            "n_folds": 2,
            "metric": "miou",
            "fold_results": [
                {"fold": 0, "status": "success", "metrics": {"miou": 0.71}},
                {"fold": 1, "status": "success", "metrics": {"miou": 0.75}},
            ],
            "aggregate": {"miou": {"mean": 0.73, "std": 0.02}},
        }

    def test_one_row_per_fold_plus_the_aggregate(self) -> None:
        tex = cv_to_latex(self._report())
        assert "1 & 0.7100" in tex
        assert "2 & 0.7500" in tex
        assert r"\textbf{Mean $\pm$ SD ($n-1$)}" in tex
        assert r"0.7300 $\pm$ 0.0200" in tex

    def test_folds_are_numbered_from_one_for_the_reader(self) -> None:
        # fold indices are 0-based internally; a table saying "fold 0" reads wrong
        tex = cv_to_latex(self._report())
        assert not any(line.strip().startswith("0 &") for line in tex.splitlines())


class TestStoppedRunsInTheTables:
    """A stopped run's table says what ran, not what was asked (ADR-111).

    The .tex is the paper-ready file: a cut fold's half-trained metric printed
    as an ordinary row, under a caption claiming every fold, is exactly the
    transcription-free error the table exists to prevent.
    """

    def _stopped_cv(self) -> dict[str, Any]:
        return {
            "n_folds": 5,
            "metric": "r2",
            "fold_results": [
                {"fold": 0, "status": "success", "metrics": {"r2": 0.81}},
                {"fold": 1, "status": "stopped", "metrics": {"r2": 0.12}},
            ],
            "aggregate": {"r2": {"mean": 0.81, "std": None, "n": 1}},
            "stopped": True,
        }

    def test_a_cut_fold_shows_its_status_not_its_metric(self) -> None:
        tex = cv_to_latex(self._stopped_cv())

        assert "0.1200" not in tex
        cut_row = next(
            line for line in tex.splitlines() if "stopped" in line and "&" in line
        )
        assert cut_row.strip().startswith("2 (stopped) & ---")

    def test_the_caption_counts_the_folds_that_ran(self) -> None:
        tex = cv_to_latex(self._stopped_cv())

        caption = next(line for line in tex.splitlines() if r"\caption" in line)
        assert "1 of 5 folds" in caption
        assert "1 stopped" in caption
        assert "3 not run" in caption
        assert r"0.8100 $\pm$ ---" in tex  # one fold has no spread

    def test_a_failed_fold_is_marked_too(self) -> None:
        report = self._stopped_cv()
        report["fold_results"][1]["status"] = "failed"
        report["fold_results"][1]["metrics"] = {}

        tex = cv_to_latex(report)

        assert "2 (failed) & ---" in tex
        assert "1 failed" in tex

    def test_a_complete_cv_caption_is_unchanged(self) -> None:
        tex = cv_to_latex(
            {
                "n_folds": 2,
                "fold_results": [
                    {"fold": 0, "status": "success", "metrics": {"r2": 0.7}},
                    {"fold": 1, "status": "success", "metrics": {"r2": 0.8}},
                ],
                "aggregate": {"r2": {"mean": 0.75, "std": 0.07, "n": 2}},
            }
        )

        assert r"\caption{Experiment: 2-fold cross-validation." in tex

    def test_cv_caption_declares_the_per_fold_epoch_selection(self) -> None:
        caption = _caption(cv_to_latex(TestCvTable()._report()))

        assert "selected on its own fold's validation split" in caption
        assert "optimistic" in caption

    def test_partial_cv_caption_declares_it_too(self) -> None:
        report = TestCvTable()._report()
        report["stopped"] = True
        report["n_folds"] = 5

        caption = _caption(cv_to_latex(report))

        assert "folds finished" in caption
        assert "selected on its own fold's validation split" in caption

    def test_cv_caption_names_the_last_epoch_rule(self) -> None:
        report = TestCvTable()._report()
        report["select_on"] = "last"

        caption = _caption(cv_to_latex(report))

        assert "scored at its last trained epoch" in caption
        assert "optimistic" not in caption

    def test_partial_cv_caption_names_the_last_epoch_rule_too(self) -> None:
        report = TestCvTable()._report()
        report["select_on"] = "last"
        report["n_folds"] = 5

        caption = _caption(cv_to_latex(report))

        assert "folds finished" in caption
        assert "scored at its last trained epoch" in caption

    def test_an_explicit_best_rule_keeps_the_caption_of_old_reports(self) -> None:
        report = TestCvTable()._report()
        old = _caption(cv_to_latex(report))
        report["select_on"] = "best"

        assert _caption(cv_to_latex(report)) == old

    def test_replicates_list_only_the_seeds_that_finished(self) -> None:
        report = _replicates_report()
        report["seeds"] = [42, 43, 44, 45, 46]
        report["trials"] = [
            {"seed": 42, "status": "success"},
            {"seed": 43, "status": "success"},
            {"seed": 44, "status": "stopped"},
        ]
        report["successful_replicates"] = 2

        tex = replicates_to_latex(report)

        note = next(line for line in tex.splitlines() if "Seeds:" in line)
        assert "Seeds: 42, 43 (2 of 5 requested" in note
        assert "44" not in note.split("Seeds:")[1].split(")")[0].replace("of 5", "")

    def test_a_stopped_sweep_says_how_many_were_planned(self) -> None:
        report = {
            "mode": "grid",
            "metric": "accuracy",
            "total_trials": 2,
            "planned_trials": 6,
            "stopped_count": 1,
            "stopped": True,
            "best_trial": {"trial_index": 0},
            "trials": [
                {
                    "status": "success",
                    "overrides": {"training.learning_rate": 0.001},
                    "metrics": {"accuracy": 0.93},
                },
                {"status": "stopped", "overrides": {}, "metrics": {}},
            ],
        }

        tex = sweep_to_latex(report)

        assert "1 of 2 trials succeeded" in tex
        assert "stopped after 2 of 6 planned trials" in tex
        assert "1 stopped" in tex


class TestComparisonTable:
    def _comparisons(self) -> list[dict[str, Any]]:
        return [
            {
                "label_a": "novo",
                "label_b": "baseline",
                "mean_difference": 0.045,
                "ci_low": 0.021,
                "ci_high": 0.070,
                "test": "paired_t",
                "p_value": 0.0031,
                "effect_size": 1.42,
                "significant": True,
            },
            {
                "label_a": "novo",
                "label_b": "ablação",
                "mean_difference": 0.004,
                "ci_low": -0.010,
                "ci_high": 0.019,
                "test": "wilcoxon",
                "p_value": 0.4210,
                "effect_size": 0.12,
                "significant": False,
            },
        ]

    def test_stars_only_the_significant_row(self) -> None:
        tex = comparison_to_latex(self._comparisons())
        lines = [line for line in tex.splitlines() if "vs" in line]
        assert r"$^{*}$" in lines[0]
        assert r"$^{*}$" not in lines[1]

    def test_note_states_the_multiple_comparison_correction(self) -> None:
        tex = comparison_to_latex(self._comparisons())
        assert "Holm-Bonferroni" in tex
        assert r"\alpha=0.05" in tex

    def test_note_names_the_seeds_a_non_finite_metric_took_out(self) -> None:
        tex = comparison_to_latex(
            self._comparisons(), non_finite_seeds={"novo": [3, 5], "base": [7]}
        )

        assert "non-finite" in tex
        assert "novo: 3, 5" in tex
        assert "base: 7" in tex

    def test_the_non_finite_note_is_in_portuguese_too(self) -> None:
        from visionforge.utils.messages import using_lang

        with using_lang("pt"):
            tex = comparison_to_latex(
                self._comparisons(), non_finite_seeds={"novo": [3]}
            )

        assert "não finita" in tex
        assert "novo: 3" in tex

    def test_no_non_finite_note_when_no_seed_was_left_out(self) -> None:
        assert "non-finite" not in comparison_to_latex(
            self._comparisons(), non_finite_seeds={}
        )
        assert "non-finite" not in comparison_to_latex(self._comparisons())

    def test_report_to_latex_passes_alpha_and_the_excluded_seeds(self) -> None:
        report = {
            "comparisons": self._comparisons(),
            "alpha": 0.01,
            "non_finite_seeds": {"novo": [4]},
        }

        tex = report_to_latex(report) or ""

        assert r"\alpha=0.01" in tex
        assert "novo: 4" in tex

    def test_test_name_is_human_readable(self) -> None:
        assert r"paired t" in comparison_to_latex(self._comparisons())

    def test_caption_names_the_interval_of_each_test(self) -> None:
        rows = self._comparisons()
        rows[0]["ci_method"] = "t"
        rows[1]["ci_method"] = "hodges_lehmann"

        caption = _caption(comparison_to_latex(rows))

        assert r"95\% CI of the difference" in caption
        assert r"Student $t$ of the mean" in caption
        assert "Hodges-Lehmann over the Walsh averages" in caption
        assert "bootstrap" not in caption

    def test_a_report_without_the_method_is_labelled_bootstrap(self) -> None:
        # Reports written before ADR-187 carry percentile bootstrap intervals.
        caption = _caption(comparison_to_latex(self._comparisons()))

        assert "percentile bootstrap" in caption
        assert "Hodges-Lehmann" not in caption

    def test_an_unbounded_interval_is_a_dash(self) -> None:
        rows = self._comparisons()
        rows[1].update(ci_low=None, ci_high=None, ci_method="hodges_lehmann")

        row = next(
            line for line in comparison_to_latex(rows).splitlines() if "ablação" in line
        )

        assert "& --- &" in row
        assert "None" not in row


def _caption(tex: str) -> str:
    return next(line for line in tex.splitlines() if r"\caption{" in line)


def _model_comparison_report(*, stopped: bool = False) -> dict[str, Any]:
    """The report of a single-seed model comparison, ranked best first."""
    trials: list[dict[str, Any]] = [
        {
            "model_arch": "resnet50",
            "status": "success",
            "metrics": {"r2": 0.9123, "rmse": 0.31},
            "training_time_s": 12.5,
            "error": "",
            "run_dir": None,
        },
        {
            "model_arch": "efficientnet_b1",
            "status": "success",
            "metrics": {"r2": 0.88, "rmse": 0.35},
            "training_time_s": 13.04,
            "error": "",
            "run_dir": None,
        },
        {
            "model_arch": "vit_b_16",
            "status": "stopped" if stopped else "failed",
            "metrics": {},
            "training_time_s": None,
            "error": "boom",
            "run_dir": None,
        },
    ]
    return {
        "metric": "r2",
        "metric_direction": "higher",
        "trials": trials,
        "top_3": trials[:2],
        "total_ran": 3,
        "failed_count": 0 if stopped else 1,
        "stopped_count": 1 if stopped else 0,
        "stopped": stopped,
        "planned_trials": 5 if stopped else 3,
    }


class TestModelComparisonTable:
    def test_structure_is_a_valid_booktabs_table(self) -> None:
        tex = model_comparison_to_latex(_model_comparison_report())
        assert tex.startswith(r"\begin{table}[htbp]")
        assert r"\label{tab:model_comparison}" in tex
        assert r"\begin{tabular}{llrr}" in tex
        assert (
            tex.index(r"\toprule") < tex.index(r"\midrule") < tex.index(r"\bottomrule")
        )

    def test_header_names_the_architecture_metric_and_time(self) -> None:
        tex = model_comparison_to_latex(_model_comparison_report())
        assert r"\# & Architecture & r2 & Time (s) \\" in tex

    def test_lists_only_successful_architectures_in_rank_order(self) -> None:
        tex = model_comparison_to_latex(_model_comparison_report())
        rows = [line.strip() for line in tex.splitlines() if " & " in line]
        assert rows[1:] == [
            r"1 & resnet50 & 0.9123 & 12.5 \\",
            r"2 & efficientnet\_b1 & 0.8800 & 13.0 \\",
        ]
        assert "vit" not in tex

    def test_caption_says_it_is_one_seed_and_names_the_ranking_metric(self) -> None:
        tex = model_comparison_to_latex(
            _model_comparison_report(), experiment="reg_cmp"
        )
        assert (
            r"\caption{reg\_cmp: model comparison on a single seed, ranked by r2.}"
            in tex
        )

    def test_note_makes_no_statistical_claim(self) -> None:
        tex = model_comparison_to_latex(_model_comparison_report())
        assert "2 of 3 architectures succeeded." in tex
        assert "one seed gives no interval or test" in tex
        assert "replicated comparison" in tex
        for claim in ("significant", "CI", "$p$", r"\pm", r"\star"):
            assert claim not in tex

    def test_a_stopped_comparison_says_how_many_were_planned(self) -> None:
        tex = model_comparison_to_latex(_model_comparison_report(stopped=True))
        assert "2 of 3 architectures succeeded." in tex
        assert (
            "The comparison was stopped after 3 of 5 planned architectures "
            "(1 stopped before finishing)." in tex
        )

    def test_a_report_without_planned_trials_counts_what_ran(self) -> None:
        report = _model_comparison_report(stopped=True)
        report["stopped_count"] = 0
        del report["planned_trials"]
        tex = model_comparison_to_latex(report)
        assert "stopped after 3 of 3 planned architectures." in tex

    def test_report_to_latex_recognizes_it(self) -> None:
        tex = report_to_latex(_model_comparison_report(), experiment="reg_cmp")
        assert tex == model_comparison_to_latex(
            _model_comparison_report(), experiment="reg_cmp"
        )


class TestDispatch:
    def test_recognizes_each_report_shape(self) -> None:
        assert "tab:replicates" in (report_to_latex(_replicates_report()) or "")
        assert "tab:cv" in (report_to_latex(TestCvTable()._report()) or "")
        assert "tab:sweep" in (report_to_latex(TestSweepTable()._report()) or "")

    def test_unknown_shape_yields_no_table_instead_of_a_broken_one(self) -> None:
        assert report_to_latex({"metrics": {"accuracy": 0.9}}) is None
        assert report_to_latex({}) is None


class TestSmallSampleCaveat:
    """A tight interval from 2 seeds implies precision that does not exist;
    the table must say so where the reader will see it."""

    def test_warns_below_five_seeds(self) -> None:
        report = _replicates_report()
        report["successful_replicates"] = 2
        tex = replicates_to_latex(report)
        assert "Caution" in tex
        assert "$n<5$" in tex

    def test_no_caveat_once_there_are_enough_seeds(self) -> None:
        report = _replicates_report()
        report["successful_replicates"] = 10
        assert "Caution" not in replicates_to_latex(report)


class TestUnderpoweredWarning:
    """ "Not significant" from a test that could never reject is not a
    finding; the table has to say so where a reader cannot miss it."""

    def test_warns_when_the_test_could_not_reject(self) -> None:
        comparisons = [
            {
                "label_a": "a",
                "label_b": "b",
                "mean_difference": 0.10,
                "ci_low": 0.08,
                "ci_high": 0.12,
                "test": "wilcoxon",
                "p_value": 0.0625,
                "effect_size": 3.0,
                "significant": False,
                "underpowered": True,
                "min_achievable_p": 0.0625,
            }
        ]
        tex = comparison_to_latex(comparisons)
        assert "Underpowered" in tex
        assert "0.0625" in tex

    def test_silent_when_the_test_had_power(self) -> None:
        comparisons = [
            {
                "label_a": "a",
                "label_b": "b",
                "mean_difference": 0.10,
                "test": "paired_t",
                "p_value": 0.001,
                "effect_size": 3.0,
                "significant": True,
                "underpowered": False,
                "min_achievable_p": 0.0,
            }
        ]
        assert "Underpowered" not in comparison_to_latex(comparisons)


def _body(report: dict[str, Any]) -> list[list[str]]:
    """The table's body, cell by cell."""
    tex = report_to_latex(report)
    assert tex is not None
    body = tex.split(r"\midrule")[1].split(r"\bottomrule")[0]
    return [
        [cell.strip() for cell in line.replace(r"\\", "").split("&")]
        for line in body.strip().splitlines()
    ]


class TestSmallValuesSurvive:
    """Fixed decimals turned a searched 3e-6 and an MSE of 1.2e-5 into zeros."""

    @staticmethod
    def _sweep(overrides: dict[str, Any], mse: float) -> dict[str, Any]:
        trial = {
            "status": "success",
            "overrides": overrides,
            "metrics": {"mse": mse},
            "training_time_s": 0.04,
        }
        return {"metric": "mse", "trials": [trial], "best_trial": {}}

    @pytest.mark.parametrize(
        ("value", "shown"),
        [
            (3e-6, "3e-06"),
            (0.001, "0.001"),
            (0.25, "0.25"),
            (0.00123456789, "0.00123457"),
            (16, "16"),
            (16.0, "16"),
            (131072, "131072"),
            (True, "True"),
            ("adam_w", r"adam\_w"),
            (None, "---"),
            (float("nan"), "---"),
        ],
    )
    def test_a_searched_value_is_written_as_it_was_searched(
        self, value: Any, shown: str
    ) -> None:
        assert _body(self._sweep({"training.x": value}, 0.5))[0][1] == shown

    @pytest.mark.parametrize(
        ("value", "shown"),
        [
            (1.2e-5, "1.2e-05"),
            (-4.9e-5, "-4.9e-05"),
            (0.0003, "0.0003"),
            (0.91234, "0.9123"),
            (0.0, "0.0000"),
            (1e-18, "0.0000"),  # rounding noise, not a measurement
            (1e-12, "0.0000"),  # the cut itself
            (-2e-12, "-2e-12"),
        ],
    )
    def test_a_metric_keeps_four_decimals_unless_they_are_all_zero(
        self, value: float, shown: str
    ) -> None:
        row = _body(self._sweep({"training.x": 1}, value))[0]
        assert row[2] == shown
        assert row[3] == "0.0"  # seconds stay as they were

    def test_the_other_tables_keep_a_small_mse_too(self) -> None:
        mse = {"mean": 1.2e-5, "std": 3e-6}
        replicates = {"aggregates": {"mse": mse}, "seeds": [0, 1], "metric": "mse"}
        assert _body(replicates)[0][1:3] == ["1.2e-05", "3e-06"]
        fold = {"fold": 0, "status": "success", "metrics": {"mse": 1.2e-5}}
        cv = {"fold_results": [fold], "aggregate": {"mse": mse}, "n_folds": 1}
        assert _body(cv)[0][1] == "1.2e-05"
        assert _body(cv)[1][1] == r"1.2e-05 $\pm$ 3e-06"
        pair = {
            "label_a": "a",
            "label_b": "b",
            "mean_difference": 2e-5,
            "p_value": 4e-5,
        }
        assert _body({"comparisons": [pair]})[0][1] == "2e-05"
        assert _body({"comparisons": [pair]})[0][4] == "4e-05"
