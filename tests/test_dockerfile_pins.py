"""The Dockerfile takes torch floors from pyproject.toml and pins its images."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")


def test_torch_floors_are_not_repeated_in_dockerfile() -> None:
    code = "\n".join(
        line for line in DOCKERFILE.splitlines() if not line.lstrip().startswith("#")
    )
    assert not re.search(r"""["']?torch(vision)?\s*(>=|<=|==|~=|!=|>|<)\s*\d""", code)


def test_torch_is_installed_through_the_cuda_tag_extra() -> None:
    assert '".[${CUDA_TAG}]"' in DOCKERFILE


def test_cuda_tags_are_pyproject_extras() -> None:
    extras = PYPROJECT["project"]["optional-dependencies"]
    default = re.search(r"^ARG CUDA_TAG=(\w+)", DOCKERFILE, re.M)
    assert default is not None
    assert default.group(1) in extras
    compose_tags = re.findall(r"CUDA_TAG:\s*(\w+)", COMPOSE)
    assert len(compose_tags) >= 2
    assert set(compose_tags) <= set(extras)


def test_images_are_pinned_to_explicit_versions() -> None:
    node = re.search(r"^FROM node:(\S+) AS web", DOCKERFILE, re.M)
    assert node is not None
    assert re.fullmatch(r"\d+\.\d+\.\d+-slim", node.group(1))
    uv = re.search(r"--from=ghcr\.io/astral-sh/uv:(\S+) ", DOCKERFILE)
    assert uv is not None
    assert re.fullmatch(r"\d+\.\d+\.\d+", uv.group(1))


def test_node_image_matches_ci_major() -> None:
    # Every setup-node step, not any of them: one job left on an older major
    # builds or tests the SPA on a runtime the image does not ship.
    ci_majors = {
        str(step.get("with", {}).get("node-version")).split(".")[0]
        for job in yaml.safe_load(CI)["jobs"].values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("actions/setup-node@")
    }
    node = re.search(r"^FROM node:(\d+)\.", DOCKERFILE, re.M)
    assert node is not None
    assert ci_majors == {node.group(1)}


def test_final_install_replaces_the_stub_package() -> None:
    assert "--reinstall-package visionforge" in DOCKERFILE
