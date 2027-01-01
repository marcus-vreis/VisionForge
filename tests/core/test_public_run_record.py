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


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("canary@interno.example:repos/x.git", "interno.example:repos/x.git"),
        ("canary@interno.example:x.git", "interno.example:x.git"),
        ("canary@servidor:dados/gatos", "servidor:dados/gatos"),
        ("canary@10.0.0.5:repos/x.git", "10.0.0.5:repos/x.git"),
        ("canary@[::1]:repos/x.git", "[::1]:repos/x.git"),
        ("canary@host.org:~/x.git", "host.org:x.git"),
        ("canary@host.org:/home/ana/x.git", "host.org:x.git"),
        # The login may be an e-mail address.
        ("canary@lab.org@host.org:repos/x.git", "host.org:repos/x.git"),
        (
            "clonado de canary@host.org:lab/x.git, em ~/x.csv",
            "clonado de host.org:lab/x.git, em x.csv",
        ),
        ("--origin=canary@host.org:lab/x.git", "--origin=host.org:lab/x.git"),
        ('{"origin":"canary@host.org:lab/x.git"}', '{"origin":"host.org:lab/x.git"}'),
        (
            "git@github.com:lab/x.git e canary@host.org:lab/y.git",
            "git@github.com:lab/x.git e host.org:lab/y.git",
        ),
        # A Windows account comes with its domain, or a dot for this computer.
        (r"DOM\canary@interno.example:repos/x.git", "interno.example:repos/x.git"),
        (r"DOM\\canary@servidor:dados/gatos", "servidor:dados/gatos"),
        (r".\canary@servidor:dados/gatos", "servidor:dados/gatos"),
        (
            r"clonado de lab.example\canary@host.org:lab/x.git, em ~/x.csv",
            "clonado de host.org:lab/x.git, em x.csv",
        ),
        # An IPv6 host may name its network interface.
        ("canary@[fe80::1%eth0]:repos/x.git", "[fe80::1%eth0]:repos/x.git"),
        ("canary@[fe80::1%25eth0]:repos/x.git", "[fe80::1%25eth0]:repos/x.git"),
        # The path of a Windows host starts at a drive.
        (r"canary@servidor:C:\dados\x", "servidor:x"),
        (r"DOM\canary@servidor:C:\dados\x", "servidor:x"),
        # No e-mail address has a bare IP for a host: a single name is a path.
        ("canary@10.0.0.5:repo", "10.0.0.5:repo"),
        ("canary@[::1]:repo", "[::1]:repo"),
        # A port, or a folder that is a number: the user is an account either way.
        ("canary@host.org:8080/lab", "host.org:8080/lab"),
        ("canary@host.org:0.24/x.git", "host.org:0.24/x.git"),
        ("[canary@host.org:2222]:repos/x.git", "[host.org:2222]:repos/x.git"),
        # A host may be called like the metric.
        ("canary@iou:repos/x.git", "iou:repos/x.git"),
        ("canary@iou.example:0.5/x.git", "iou.example:0.5/x.git"),
        # On that host only the name of the metric is told from an account.
        ("canary@iou:0.5/x.git", "iou:0.5/x.git"),
        ("canary@IoU:.5/x.git", "IoU:.5/x.git"),
        ("canaryAP@iou:0.5/x.git", "iou:0.5/x.git"),
        (r"DOM\canary@iou:0.5/x.git", "iou:0.5/x.git"),
        ("ap@iou:0.5/x.git", "iou:0.5/x.git"),
    ],
)
def test_a_short_git_address_loses_its_user(value: str, expected: str) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        # An e-mail address in free text.
        "a@b.com",
        "Contato: ana@lab.org.",
        "ana@lab.org: ver pasta dados/gatos",
        "mailto:ana@lab.org",
        "ana@lab.org:urgente",
        r"DOM\ana@lab.org: ver pasta dados/gatos",
        r"ana@lab.org:sim\nao",
        # A host and its port.
        "localhost:8080",
        "host.org:5432/dados",
        "ana@lab.org:8080",
        "ana@10.0.0.5:8080",
        "ana@10.0.0.5: ver a pasta",
        # Text with a colon.
        "treino: dados/gatos",
        "10:30",
        # A metric, a digest and a package version also hold an @ and a colon.
        "mAP@0.5:0.95",
        "mAP@0.5:0.95/val",
        "mAP@50:95",
        "AP@[.5:.95]:val",
        "AP@IoU:0.5/0.95",
        "mAP@IoU:.5/.95",
        "melhor AP@iou:0.75/val",
        "lab/imagem@sha256:0a1b2c",
        "torch@https://host.org/x.whl",
        # The @ is in the path of an address or of a file.
        "https://host.org/lab/x@v1:a/b",
        "dados/ana@lab:a/b.csv",
        r"dados\fotos\ana@lab:a/b.csv",
    ],
)
def test_text_that_is_not_a_short_git_address_is_unchanged(value: str) -> None:
    assert without_local_paths(value) == value


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"C:\dados\x.csv", "x.csv"),
        ("C:/dados/ana@lab.org/x.csv", "x.csv"),
        (r"lido de C:\dados\ana@lab.org: a/b", "lido de ana@lab.org: a/b"),
        ("lido de C:/dados/ana@lab:a/b agora", "lido de b agora"),
    ],
)
def test_a_windows_path_with_an_at_sign_is_only_a_path(
    value: str, expected: str
) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            r"Pasta não encontrada: C:\Users\Ana Silva\datasets\gatos",
            "Pasta não encontrada: gatos",
        ),
        (
            "[Errno 2] No such file or directory: "
            r"'C:\\Users\\Ana Silva\\datasets\\gatos\\a.png'",
            "[Errno 2] No such file or directory: 'a.png'",
        ),
        (r"lido de c:\users\Ana Silva\x.csv agora", "lido de x.csv agora"),
        (r"lido de \\servidor\Users\Ana Silva\x.csv agora", "lido de x.csv agora"),
        ("Pasta '/Users/Ana Silva/datasets/gatos' vazia", "Pasta 'gatos' vazia"),
        ("lido de /mnt/c/Users/Ana Silva/x.csv agora", "lido de x.csv agora"),
        ("lido de file:///home/Ana Silva/x.csv agora", "lido de x.csv agora"),
    ],
)
def test_an_account_name_with_a_space_leaves_the_text(
    value: str, expected: str
) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Text after a path is not part of the account.
        (r"copiado de C:\Users\ana para D:\dados\x", "copiado de ~ para x"),
        ("copiado de /home/ana para /home/bia/x", "copiado de ~ para x"),
        ("em /home/ana/gatos ou dados/x", "em gatos ou dados/x"),
        ("em /home/ana, ou dados/x", "em ~, ou dados/x"),
        # Read as an account with spaces: losing text beats leaking a name.
        ("em /home/ana ou rede/x", "em x"),
    ],
)
def test_where_an_account_name_ends(value: str, expected: str) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (r"C:\Users\Ana Silva", "~"),
        ("C:/Users/ana/", "~"),
        (r"\\servidor\Users\Ana Silva", "~"),
        ("/home/ana", "~"),
        ("/mnt/c/Users/Ana Silva", "~"),
        ("file:///home/ana", "~"),
        ("~ana/", "~"),
        (r"Pasta 'C:\Users\Ana Silva' vazia", "Pasta '~' vazia"),
        (
            r"[WinError 5] Access is denied: 'C:\\Users\\Ana Silva'",
            "[WinError 5] Access is denied: '~'",
        ),
        ('"/home/Ana Silva/" e "/dados/x"', '"~" e "/dados/x"'),
        ("(em /home/ana.silva).", "(em ~)."),
        ("caiu em /home/ana: disco cheio", "caiu em ~: disco cheio"),
        # Known limit: only the first word is told from the text that follows.
        (r"Pasta C:\Users\Ana Silva vazia", "Pasta ~ Silva vazia"),
    ],
)
def test_a_path_that_ends_at_the_account_does_not_name_it(
    value: str, expected: str
) -> None:
    assert without_local_paths(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "/home",
        "home/ana",
        "https://example.org/home/ana",
        "'https://example.org/home/ana'",
        "'src/home/ana'",
    ],
)
def test_a_home_that_holds_no_account_is_not_one(value: str) -> None:
    expected = "home" if value == "/home" else value
    assert without_local_paths(value) == expected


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
