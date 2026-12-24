"""Download Oxford-IIIT Pet and Oxford 102 Flowers and lay them out as class folders.

The two benchmarks of PROTOCOL.md's Deviation 2. Each is written once, as
``train/``, ``val/`` and ``test/`` folders of one folder per class, with a
``prepared.json`` beside them saying where the files came from and how many
landed in each split. Flowers keeps its published three splits. Pet publishes
only trainval and test, so its validation split is a stratified fraction of
trainval drawn once with a fixed seed, for the reason make_subset.py gives.

Usage:
    python research/seed_variance/prepare_benchmarks.py            # both
    python research/seed_variance/prepare_benchmarks.py --only pets
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# URLs and MD5s as pinned by torchvision 0.29.1 (datasets/oxford_iiit_pet.py,
# datasets/flowers102.py); the download fails on a file that does not match.
PETS_BASE = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"
PETS_FILES = {
    "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
}
FLOWERS_BASE = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/"
FLOWERS_FILES = {
    "102flowers.tgz": "52808999861908f626f3c1f4e79d11fa",
    "imagelabels.mat": "e0620be6f572b9609742df49c70aed4d",
    "setid.mat": "a5357ecc9cb78c4bef273ce3793fc85c",
}
FLOWERS_SPLITS = {"train": "trnid", "val": "valid", "test": "tstid"}
FOLDERS = {
    "pets": ROOT / "datasets" / "Classification - oxford-pets",
    "flowers102": ROOT / "datasets" / "Classification - flowers102",
}


def _refuse_existing(dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; a dataset is laid out once.")


def _place(files: list[tuple[Path, str]], split_dir: Path) -> dict[str, int]:
    """Copy each (file, class) into ``split_dir/<class>/``; the count per class."""
    for source, label in files:
        target = split_dir / label
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target / source.name)
    return dict(sorted(Counter(label for _, label in files).items()))


def _write_record(dst: Path, record: dict[str, Any]) -> None:
    (dst / "prepared.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def pet_listing(listing: Path, images: Path) -> list[tuple[Path, str]]:
    """The (image, breed) pairs of one of Pet's split files.

    A line is ``<breed>_<number> <class id> <species> <breed id>``; the breed is
    the image name without its number, which is what the class folder is called.
    """
    pairs = []
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        stem = line.split()[0]
        pairs.append((images / f"{stem}.jpg", stem.rsplit("_", 1)[0]))
    return pairs


def layout_pets(
    raw: Path, dst: Path, *, val_fraction: float = 0.2, seed: int = 2026
) -> dict[str, dict[str, int]]:
    """Write Pet's class folders: test whole, trainval split into train and val.

    Returns the per-class counts of each split.

    Raises:
        FileExistsError: ``dst`` already exists.
        ValueError: ``val_fraction`` outside (0, 1).
    """
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    _refuse_existing(dst)
    images, lists = raw / "images", raw / "annotations"
    by_breed: dict[str, list[Path]] = {}
    for image, breed in pet_listing(lists / "trainval.txt", images):
        by_breed.setdefault(breed, []).append(image)

    rng = random.Random(seed)
    train: list[tuple[Path, str]] = []
    val: list[tuple[Path, str]] = []
    for breed in sorted(by_breed):
        files = sorted(by_breed[breed])
        held = set(rng.sample(files, max(1, round(len(files) * val_fraction))))
        val += [(f, breed) for f in files if f in held]
        train += [(f, breed) for f in files if f not in held]

    counts = {
        "train": _place(train, dst / "train"),
        "val": _place(val, dst / "val"),
        "test": _place(pet_listing(lists / "test.txt", images), dst / "test"),
    }
    _write_record(
        dst,
        {
            "source": PETS_BASE,
            "md5": PETS_FILES,
            "splits": "test.txt whole; trainval.txt split into train and val",
            "val_fraction": val_fraction,
            "seed": seed,
            "counts": counts,
        },
    )
    return counts


def layout_flowers(raw: Path, dst: Path) -> dict[str, dict[str, int]]:
    """Write Flowers' class folders from its published train, val and test ids.

    Returns the per-class counts of each split.

    Raises:
        FileExistsError: ``dst`` already exists.
    """
    from scipy.io import loadmat

    _refuse_existing(dst)
    labels = loadmat(str(raw / "imagelabels.mat"))["labels"].ravel()
    ids = loadmat(str(raw / "setid.mat"))
    counts = {}
    for split, key in FLOWERS_SPLITS.items():
        files = [
            (
                raw / "jpg" / f"image_{int(i):05d}.jpg",
                f"class_{int(labels[int(i) - 1]):03d}",
            )
            for i in ids[key].ravel()
        ]
        counts[split] = _place(files, dst / split)
    _write_record(
        dst,
        {
            "source": FLOWERS_BASE,
            "md5": FLOWERS_FILES,
            "splits": "setid.mat as published (trnid, valid, tstid)",
            "counts": counts,
        },
    )
    return counts


def download(name: str, raw: Path) -> None:
    """Fetch and unpack one benchmark's published files into ``raw``."""
    from torchvision.datasets.utils import download_and_extract_archive, download_url

    base, files = (
        (PETS_BASE, PETS_FILES) if name == "pets" else (FLOWERS_BASE, FLOWERS_FILES)
    )
    for filename, md5 in files.items():
        if filename.endswith(".mat"):
            download_url(base + filename, str(raw), md5=md5)
        else:
            download_and_extract_archive(base + filename, str(raw), md5=md5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(FOLDERS))
    parser.add_argument("--raw", type=Path, default=ROOT / "datasets" / "_raw")
    args = parser.parse_args()
    for name in [args.only] if args.only else sorted(FOLDERS):
        raw = args.raw / name
        download(name, raw)
        layout = layout_pets if name == "pets" else layout_flowers
        counts = layout(raw, FOLDERS[name])
        totals = {split: sum(per.values()) for split, per in counts.items()}
        print(f"[done] {name}: {totals} in {len(counts['train'])} classes")


if __name__ == "__main__":
    main()
