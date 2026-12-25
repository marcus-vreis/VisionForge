"""A run record leaving the computer keeps only the final name of local paths."""

from __future__ import annotations

import pytest

from visionforge.core.public_run_record import without_local_paths


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"C:\Users\ana\Documents\VisionForge\datasets\gatos", "gatos"),
        ("C:/Users/ana/datasets/gatos/", "gatos"),
        (r"\\servidor\lab\datasets\gatos", "gatos"),
        ("/home/ana/datasets/gatos", "gatos"),
        ("/content/drive/MyDrive/gatos", "gatos"),
        ("~/datasets/gatos", "gatos"),
        (r"~\datasets\gatos", "gatos"),
        ("~ana/datasets/gatos", "gatos"),
        ("file:///home/ana/x", "x"),
        ("file:///data/ana/Meus Dados/x", "x"),
        ("file:/home/ana/x", "x"),
        ("file://localhost/home/ana/x", "x"),
        ("file:///C:/Users/ana/datasets/gatos", "gatos"),
        (r"file:\\servidor\lab\gatos", "gatos"),
        ("FILE:///home/ana/x", "x"),
    ],
)
def test_a_whole_path_becomes_its_final_name(value: str, expected: str) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            r"Falhou ao ler C:\Users\ana\datasets\gatos\a.png agora",
            "Falhou ao ler a.png agora",
        ),
        (
            "Pasta '/home/ana/datasets/gatos' vazia",
            "Pasta 'gatos' vazia",
        ),
        ("cache em /root/.cache/torch/hub e /content/x.pt", "cache em hub e x.pt"),
        ("Falhou ao abrir file:///home/ana/x.csv agora", "Falhou ao abrir x.csv agora"),
        ("lido de 'file:///D:/dados/ana/x.csv'", "lido de 'x.csv'"),
        ("cache em ~/.cache/torch/hub cheio", "cache em hub cheio"),
        (r"--labels=~\dados\x.csv", "--labels=x.csv"),
        ("pasta ~ana/gatos vazia", "pasta gatos vazia"),
        ("~ms/step, lido de ~/x.csv", "~ms/step, lido de x.csv"),
        # Only a unit per unit is a rate; an account may be called like a unit.
        ("cache em ~ms/dados cheio", "cache em dados cheio"),
        ("cache em ~ana/step cheio", "cache em step cheio"),
        ("cache em ~ms/step/x.csv", "cache em x.csv"),
        ("cache em ~ms/step.csv", "cache em step.csv"),
        (r"cache em ~ms\step", "cache em step"),
    ],
)
def test_a_path_inside_text_becomes_its_final_name(value: str, expected: str) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "resnet18",
        "weights/best.pt",
        "https://zenodo.org/home/records/1",
        "/",
        "val/accuracy",
        "Windows-11-10.0.26300-SP0",
        "https://example.org/~ana/gatos",
        "profile:/x",
        "file: x.csv",
        "~0.5/s",
        "~",
        "~ms/step",
        "~ms/step no fim da época",
        "custa ~ms/step.",
        "~imgs/s",
        "~GB/epoch",
        "(~s/it)",
    ],
)
def test_text_that_is_not_a_local_path_is_unchanged(value: str) -> None:
    assert without_local_paths(value) == value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://ana:canary@host.org/dados.zip", "https://host.org/dados.zip"),
        ("https://canary@github.com/lab/repo", "https://github.com/lab/repo"),
        ("ssh://git:canary@host.org/repo", "ssh://host.org/repo"),
        (
            "falhou em https://ana:canary@host.org/x e em ~/x.csv",
            "falhou em https://host.org/x e em x.csv",
        ),
        ("file://ana:canary@servidor/lab/gatos", "gatos"),
        # A quote may be part of a password; only one that closes the address ends it.
        ('https://ana:can"ary@host.org/x', "https://host.org/x"),
        ("https://ana:can'ary@host.org/x", "https://host.org/x"),
        ('["https://ana:canary@a.com","b@c.com"]', '["https://a.com","b@c.com"]'),
    ],
)
def test_an_address_loses_its_user_and_password(value: str, expected: str) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "git@github.com:lab/repo.git",
        "ssh://git@github.com/lab/repo.git",
        "https://host.org/@lab/repo",
        "https://host.org/busca?autor=ana@lab.org",
        "https://a.com ou b@c.com",
        # The @ belongs to the text after the address, not to a user in it.
        'https://a.com","b@c.com',
        r"https://a.com\",\"b@c.com",
        "['https://a.com','b@c.com']",
        '{"https://a.com:8080":"b@c.com"}',
        '<a href="https://a.com">b@c.com</a>',
    ],
)
def test_an_address_without_a_credential_is_unchanged(value: str) -> None:
    assert without_local_paths(value) == value


def test_nested_records_are_rebuilt_and_other_values_kept() -> None:
    record = {
        "config": {
            "data": {"base_dir": "/home/ana/gatos"},
            "seed": 42,
            "augment": True,
        },
        "warnings": ["sem GPU", r"D:\dados\gatos\x.jpg ignorada"],
        "metrics": {"accuracy": 0.9, "loss": None},
    }
    original = repr(record)
    assert without_local_paths(record) == {
        "config": {"data": {"base_dir": "gatos"}, "seed": 42, "augment": True},
        "warnings": ["sem GPU", "x.jpg ignorada"],
        "metrics": {"accuracy": 0.9, "loss": None},
    }
    assert repr(record) == original
