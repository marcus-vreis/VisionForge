"""Fixtures shared by the ``run.json`` contract tests."""

from __future__ import annotations

import pytest

from .run_json_corpus import Corpus, build_corpus


@pytest.fixture(scope="session")
def run_json_corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    """The records of one epoch of every task and group, trained once per session."""
    return build_corpus(tmp_path_factory.mktemp("run_json_corpus"))
