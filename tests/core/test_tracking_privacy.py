"""Which config keys ``public_parameters`` leaves out (ADR-170, ADR-172)."""

from __future__ import annotations

from pathlib import Path

import pytest

from visionforge.core.tracking_privacy import public_parameters
from visionforge.utils.config import ExperimentConfig
from visionforge.utils.detection_config import DetectionConfig


@pytest.mark.parametrize(
    "key",
    [
        "api_token",
        "Password",
        "client_secret",
        "credentials",
        "weights_path",
        "tracking_uri",
        "base_url",
        "dir",
        "dirs",
        "base_dir",
        "cache_dirs",
        "data_yaml",
        "group_manifest",
    ],
)
def test_private_keys_are_left_out(key: str) -> None:
    assert public_parameters({key: "x"}) == {}


@pytest.mark.parametrize("key", ["epochs", "direction", "dirty", "dir_mode", "lr"])
def test_other_keys_are_kept(key: str) -> None:
    assert public_parameters({key: 1}) == {key: 1}


def test_a_private_key_hides_its_whole_subtree() -> None:
    config = {"data": {"base_dir": "C:/x", "split": 0.2}, "output_dir": {"a": 1}}
    assert public_parameters(config) == {"data.split": 0.2}


def test_a_detection_config_built_on_a_data_yaml_sends_no_local_path(
    tmp_path: Path,
) -> None:
    """``data.data_yaml`` is a path too, though its name does not say so."""
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: [part]\n", encoding="utf-8")
    config = DetectionConfig.model_validate(
        {"name": "exp", "data": {"data_yaml": str(data_yaml)}}
    )
    sent = public_parameters(config.model_dump(mode="json"))
    assert sent["model.name"] == "yolo11n"
    assert not [key for key, value in sent.items() if tmp_path.name in str(value)]


@pytest.mark.parametrize(
    "path", [r"C:\Users\ana\labels.csv", "/home/ana/labels.csv", "~/labels.csv"]
)
def test_a_path_is_left_out_whatever_the_key_is_called(path: str) -> None:
    """A researcher's own task names its config fields as it likes."""
    assert public_parameters({"annotations": path, "epochs": 2}) == {"epochs": 2}


@pytest.mark.parametrize(
    "text",
    [
        "file:///home/ana/labels.csv",
        "--root=/data/ana",
        "read /data/ana/labels.csv first",
        r"~\labels.csv",
        "~ana/labels.csv",
        r"\Users\ana\labels.csv",
        r"--labels=C:\Users\ana\labels.csv",
        "/data/my folder/labels.csv",
        "~ms/step/labels.csv",
        "~ms/step, read from ~/labels.csv",
        # In a web address the ~ms is an account, whatever follows it.
        "https://example.org/~ms/step",
    ],
)
def test_a_text_that_holds_a_path_in_another_form_is_left_out(text: str) -> None:
    assert public_parameters({"annotations": text, "epochs": 2}) == {"epochs": 2}


@pytest.mark.parametrize(
    ("text", "sent"),
    [
        ("https://ana:canary@host.org/x.zip", "https://host.org/x.zip"),
        ("https://canary@github.com/lab/repo", "https://github.com/lab/repo"),
        ("ssh://git@github.com/lab/repo", "ssh://git@github.com/lab/repo"),
        ('https://a.com","b@c.com', 'https://a.com","b@c.com'),
        ("canary@interno.example:repos/x.git", "interno.example:repos/x.git"),
        ("git@github.com:lab/repo.git", "git@github.com:lab/repo.git"),
        ("ana@lab.org", "ana@lab.org"),
        ("mAP@0.5:0.95", "mAP@0.5:0.95"),
    ],
)
def test_an_address_goes_without_its_user_and_password(text: str, sent: str) -> None:
    assert public_parameters({"source": text}) == {"source": sent}


def test_a_credential_does_not_bring_back_a_text_with_a_path() -> None:
    text = "https://ana:canary@host.org/x saved in /data/ana/x"
    assert public_parameters({"source": text, "epochs": 2}) == {"epochs": 2}


@pytest.mark.parametrize(
    "value",
    [
        "yolo11n",
        "timm/resnet18.a1_in1k",
        "a/b ratio",
        "mean(x)/std(x)",
        "1 / 2",
        "%d/%m/%Y",
        "weights/best.pt",
        "../weights/best.pt",
        "https://example.org/a/b",
        "hf-hub:timm/resnet18",
        r"\d+_\w+\.png",
        "~0.5",
        "~ms/step",
        "costs ~ms/step on the CPU",
        "(~imgs/s)",
    ],
)
def test_a_text_that_is_not_a_local_path_is_kept(value: str) -> None:
    assert public_parameters({"name": value}) == {"name": value}


@pytest.mark.parametrize(
    ("section", "axes"),
    [
        (
            "random_search",
            {
                "n_trials": 10,
                "search_space": {
                    "training.learning_rate": {
                        "type": "log_uniform",
                        "low": 1e-5,
                        "high": 1e-2,
                    }
                },
            },
        ),
        (
            "grid_search",
            {"hyperparameters": {"training.learning_rate": [0.1, 0.01]}},
        ),
    ],
)
def test_the_axes_of_a_search_left_in_the_config_are_no_parameters(
    tmp_path: Path, section: str, axes: dict[str, object]
) -> None:
    """The form keeps the section when the researcher goes back to one training.

    Its keys are dotted names of other fields, and the run has one value of each.
    """
    base = {"block": "classification", "data": {"base_dir": str(tmp_path)}}
    plain = ExperimentConfig.model_validate(base).model_dump(mode="json")
    config = ExperimentConfig.model_validate({**base, section: axes})

    sent = public_parameters(config.model_dump(mode="json"))

    assert not any("search_space" in key or "hyperparameters" in key for key in sent)
    expected = public_parameters(plain)
    del expected[section]  # null there, a section here
    assert expected.items() <= sent.items()


def test_an_ambiguous_name_elsewhere_is_still_refused() -> None:
    with pytest.raises(ValueError, match="Ambiguous"):
        public_parameters({"search_space": {"training.epochs": 2}})
