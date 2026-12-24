from __future__ import annotations

import json
from typing import Any

import pytest
from make_paper_assets import (
    PAPER,
    SUMMARY,
    exploratory_macros,
    headline,
    macros,
    study_wall_hours,
    table_rows,
)


def _cell(
    dataset: str,
    architecture: str,
    *,
    noise: float,
    k1: float,
    k5: float,
    ci: tuple[float, float] = (-0.01, 0.01),
    stable_k: int = 10,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "architecture": architecture,
        "ablation": "no_aug",
        "baseline_mean": 0.9,
        "baseline_sd": 0.02,
        "delta": -0.005,
        "delta_ci95": list(ci),
        "significant_holm": False,
        "noise_to_effect": noise,
        "reversal": {"1": k1, "3": 0.2, "5": k5},
        "smallest_stable_k": stable_k,
        "seeds_for_power": 40,
        "evaluation_half_width": 0.01,
    }


CELLS = [
    _cell("usk_full", "resnet18", noise=0.4, k1=0.2, k5=0.05, stable_k=3),
    _cell(
        "usk_full", "swin_t", noise=0.5, k1=0.6, k5=0.10, ci=(0.001, 0.02), stable_k=5
    ),
    _cell("beans", "convnext_tiny", noise=3.0, k1=0.4, k5=0.30),
]


class TestHeadline:
    def test_noise_threshold_counts_the_boundary_for_half_but_not_for_one(self) -> None:
        h = headline(CELLS)
        assert (h["noise_ge_half"], h["noise_gt_one"]) == (2, 1)

    def test_k5_at_exactly_ten_percent_is_not_above(self) -> None:
        assert headline(CELLS)["k5_above"] == 1

    def test_reversal_range_and_median(self) -> None:
        h = headline(CELLS)
        assert (h["k1_min"], h["k1_median"], h["k1_max"]) == (0.2, 0.4, 0.6)

    def test_ci_excluding_zero_on_either_side(self) -> None:
        assert headline(CELLS)["ci_excludes_zero"] == 1

    def test_stable_cells_split_by_family(self) -> None:
        h = headline(CELLS)
        assert (h["stable_cnn"], h["cells_cnn"]) == (1, 2)
        assert (h["stable_transformer"], h["cells_transformer"]) == (1, 1)

    def test_evaluation_noise_counts_each_baseline_once(self) -> None:
        twin = {**CELLS[0], "ablation": "res160"}
        wide = {**CELLS[2], "evaluation_half_width": 0.05}
        h = headline([CELLS[0], twin, CELLS[1], wide])
        assert (h["eval_below_sd"], h["pairs"]) == (2, 3)


class TestMacros:
    def test_percentages_are_escaped_for_latex(self) -> None:
        hypotheses = {
            "H1": {"verdict": "supported"},
            "H2": {"verdict": "supported"},
            "H3": {
                "verdict": "rejected",
                "per_architecture": {
                    a: {"sd_full": 0.02, "sd_10pct": 0.01}
                    for a in ("resnet18", "convnext_tiny", "swin_t")
                },
            },
        }
        text = macros(headline(CELLS), hypotheses, wall_hours=16.3)
        assert "\\newcommand{\\KOneMedian}{40\\%}" in text
        assert "\\newcommand{\\HThree}{rejected}" in text


class TestTableRows:
    def test_one_row_per_cell_and_a_rule_between_datasets(self) -> None:
        lines = table_rows(CELLS).splitlines()[1:]
        assert sum(line.endswith("\\\\") for line in lines) == 3
        assert lines.index("\\midrule") == 2

    def test_signed_effect_with_interval(self) -> None:
        first = table_rows(CELLS).splitlines()[1]
        assert "-0.005 [-0.010, +0.010]" in first


class TestCommittedAssets:
    """numbers.tex and table_cells.tex are what summary.json generates today."""

    def _summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = json.loads(SUMMARY.read_text(encoding="utf-8"))
        return summary

    def test_numbers_tex_regenerates(self) -> None:
        summary = self._summary()
        text = macros(
            headline(summary["cells"]),
            summary["hypotheses"],
            study_wall_hours(),
            summary["exploratory_contrasts"],
        )
        assert text == (PAPER / "numbers.tex").read_text(encoding="utf-8")

    def test_table_cells_tex_regenerates(self) -> None:
        text = table_rows(self._summary()["cells"])
        assert text == (PAPER / "table_cells.tex").read_text(encoding="utf-8")


class TestExploratoryMacros:
    def _contrast(self, p: float, significant: bool) -> dict[str, Any]:
        return {
            "dataset": "usk_full",
            "architecture": "resnet18",
            "label_a": "no_aug",
            "label_b": "res160",
            "b_minus_a": 0.03,
            "p_value": p,
            "significant_holm": significant,
        }

    def test_names_the_smallest_significant_contrast(self) -> None:
        values = exploratory_macros(
            [self._contrast(0.03, True), self._contrast(0.0072, True)]
        )
        assert values["NExploratoryHolm"] == "2"
        assert values["ExploratoryP"] == "0.0072"
        assert values["ExploratoryCell"] == "USK-Coffee, ResNet-18"
        assert values["ExploratoryPair"] == "160 px vs.\\ no aug."
        assert values["ExploratoryDelta"] == "+0.030"

    def test_without_a_significant_contrast_only_counts(self) -> None:
        values = exploratory_macros([self._contrast(0.4, False)])
        assert values == {"NExploratory": "1", "NExploratoryHolm": "0"}

    def test_numbers_tex_has_the_exploratory_p(self) -> None:
        text = (PAPER / "numbers.tex").read_text(encoding="utf-8")
        assert "\\newcommand{\\ExploratoryP}{0.0072}" in text
        assert "\\newcommand{\\NExploratoryHolm}{1}" in text


class TestExtension:
    """The benchmarks of Deviation 2 get files of their own."""

    def _summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = json.loads(SUMMARY.read_text(encoding="utf-8"))
        return summary

    def test_the_registered_grids_hours_do_not_count_the_added_runs(self) -> None:
        from make_paper_assets import EXTENSION, REGISTERED

        both = study_wall_hours((*REGISTERED, *EXTENSION))
        assert study_wall_hours() == study_wall_hours(REGISTERED)
        assert both == pytest.approx(study_wall_hours() + study_wall_hours(EXTENSION))
        assert study_wall_hours(EXTENSION) > 0

    def test_counts_are_of_the_added_cells_and_of_all_cells(self) -> None:
        from make_paper_assets import extension_macros

        added = [
            _cell("pets", "resnet18", noise=0.2, k1=0.0, k5=0.0, stable_k=1),
            {
                **_cell("pets", "swin_t", noise=2.0, k1=0.3, k5=0.2),
                "ablation": "res160",
                "significant_holm": True,
            },
        ]
        extension = {
            "cells": added,
            "criteria": {"H1": {"verdict": "supported"}, "H2": {"verdict": "neither"}},
            "with_registered": {
                "H1": {"verdict": "supported"},
                "H2": {"verdict": "supported"},
            },
        }

        text = extension_macros(extension, CELLS, 12.34)

        for line in (
            "\\newcommand{\\NExtCells}{2}",
            "\\newcommand{\\NExtNoiseHalf}{1}",
            "\\newcommand{\\NExtKOneAbove}{1}",
            "\\newcommand{\\NExtHolm}{1}",
            "\\newcommand{\\NExtResCells}{1}",
            "\\newcommand{\\NExtResHolm}{1}",
            "\\newcommand{\\NExtNoAugHolm}{0}",
            "\\newcommand{\\ExtWallHours}{12.3}",
            "\\newcommand{\\ExtHTwo}{neither}",
            f"\\newcommand{{\\NAllCells}}{{{len(CELLS) + 2}}}",
        ):
            assert line in text, line

    def test_the_committed_extension_files_regenerate(self) -> None:
        from make_paper_assets import EXTENSION, extension_macros

        summary = self._summary()
        extension = summary["extension"]
        numbers = extension_macros(
            extension, summary["cells"], study_wall_hours(EXTENSION)
        )
        assert numbers == (PAPER / "numbers_extension.tex").read_text(encoding="utf-8")
        table = table_rows(extension["cells"])
        assert table == (PAPER / "table_extension.tex").read_text(encoding="utf-8")

    def test_every_macro_the_text_uses_is_generated(self) -> None:
        import re

        text = (PAPER / "main.tex").read_text(encoding="utf-8")
        generated = (PAPER / "numbers.tex").read_text(encoding="utf-8") + (
            PAPER / "numbers_extension.tex"
        ).read_text(encoding="utf-8")
        used = set(re.findall(r"\\((?:N?Ext|N?All)[A-Za-z]+)\{\}", text))
        assert used
        missing = {n for n in used if f"\\newcommand{{\\{n}}}" not in generated}
        assert missing == set()
