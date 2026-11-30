from __future__ import annotations

import pytest
from run_study import (
    ARCHITECTURES,
    DATASETS,
    REGISTERED,
    RESULTS,
    base_config,
    chosen_datasets,
    pairs,
    pilot_path,
)


def test_the_registered_grid_comes_first_and_the_extension_after() -> None:
    assert list(DATASETS)[: len(REGISTERED)] == REGISTERED
    assert list(DATASETS)[len(REGISTERED) :] == ["pets", "flowers102"]


def test_no_choice_is_every_dataset() -> None:
    assert chosen_datasets(None) == list(DATASETS)


def test_chosen_datasets_keep_the_grid_order() -> None:
    assert chosen_datasets("flowers102, pets") == ["pets", "flowers102"]


@pytest.mark.parametrize("names", ["pets,imagenet", " , "])
def test_a_dataset_the_study_does_not_have_is_refused(names: str) -> None:
    with pytest.raises(SystemExit, match="Unknown datasets"):
        chosen_datasets(names)


def test_pairs_of_the_chosen_datasets_only() -> None:
    assert pairs(None, ["pets"]) == [("pets", arch) for arch in ARCHITECTURES]
    assert len(pairs(None)) == len(DATASETS) * len(ARCHITECTURES)


def test_one_pair_is_taken_whatever_the_datasets_chosen() -> None:
    assert pairs("beans:swin_t", ["pets"]) == [("beans", "swin_t")]
    with pytest.raises(SystemExit, match="Unknown pair"):
        pairs("pets:vgg16")


def test_the_extension_pilot_does_not_overwrite_the_registered_one() -> None:
    assert pilot_path(REGISTERED) == RESULTS / "pilot.json"
    assert pilot_path(["pets", "flowers102"]) == RESULTS / "pilot__pets_flowers102.json"


@pytest.mark.parametrize(("dataset", "classes"), [("pets", 37), ("flowers102", 102)])
def test_an_added_dataset_trains_under_the_registered_settings(
    dataset: str, classes: int
) -> None:
    added, registered = base_config(dataset, "swin_t"), base_config("beans", "swin_t")
    assert added["model"]["num_classes"] == classes
    assert added["training"] == registered["training"]
    assert added["data"]["transforms"] == registered["data"]["transforms"]
    assert added["data"]["num_workers"] == 0
