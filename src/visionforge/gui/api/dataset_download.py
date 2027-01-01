"""One-shot dataset download to a local folder (ADR-055).

Provider-based: each provider fetches a dataset into a local directory the existing
data flow can consume, then the user points a task at it. Local-first and
user-initiated — nothing in the core training path touches the network.

torchvision built-ins are materialized into an ImageFolder layout
(``<out>/<split>/<class>/*.png``) so the classification DataModule trains on them
directly. Heavier providers (Roboflow / Kaggle / Hugging Face) land in later slices
as optional lazy extras. Each provider raises a clear error when its extra or
credentials are missing.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from visionforge.gui.api.dataset_scope import current_scope
from visionforge.utils.credentials import (
    PROVIDERS,
    load_credential,
    resolve_credential,
)
from visionforge.utils.doctor import missing_package_hint
from visionforge.utils.messages import tr

# name -> torchvision.datasets class name. All take a ``train`` kwarg and expose
# ``.classes``; items are ``(PIL.Image, int)``.
_TORCHVISION_DATASETS = {
    "cifar10": "CIFAR10",
    "cifar100": "CIFAR100",
    "mnist": "MNIST",
    "fashion_mnist": "FashionMNIST",
    "kmnist": "KMNIST",
}


@dataclass
class DatasetDownloadResult:
    """Outcome of a one-shot dataset download."""

    provider: str
    dataset: str
    out_dir: str
    total_images: int
    splits: dict[str, int] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    # Commit SHA the data was fetched at (Hugging Face); None where the provider
    # has no such notion.
    revision: str | None = None


# Where a download records what it came from, next to the data it wrote.
SOURCE_SIDECAR = ".visionforge-source.json"


def torchvision_datasets() -> list[str]:
    """Names of the supported torchvision built-in datasets."""
    return sorted(_TORCHVISION_DATASETS)


def _child(parent: Path, name: str) -> Path:
    """``parent / name``, refused unless it is a folder strictly below ``parent``.

    Split and class names can come from the request or from the provider (a
    Hugging Face dataset names its own splits and labels): ``..``, a root or a
    backslash on Windows would otherwise write next to, or above, the target.

    Raises:
        ValueError: ``name`` does not stay inside ``parent``.
    """
    # A backslash separates folders on Windows only: refused everywhere, so the
    # same name gets the same answer on every server.
    if "\\" in name:
        raise ValueError(tr("download.name_outside", name=name[:80]))
    target = parent / name
    base = parent.resolve()
    resolved = target.resolve()
    if resolved == base or not resolved.is_relative_to(base):
        raise ValueError(tr("download.name_outside", name=name[:80]))
    return target


def _materialize(ds: Any, split_dir: Path, class_names: Any, limit: int | None) -> int:
    """Write ``(PIL image, label)`` items into ``split_dir/<class>/<idx>.png``."""
    per_class: dict[str, int] = defaultdict(int)
    written = 0
    for idx in range(len(ds)):
        image, label = ds[idx]
        if class_names and label < len(class_names):
            name = str(class_names[label])
        else:
            name = str(label)
        name = name.replace("/", "_").replace(" ", "_")
        if limit is not None and per_class[name] >= limit:
            continue
        class_dir = _child(split_dir, name)
        class_dir.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(class_dir / f"{idx}.png")
        per_class[name] += 1
        written += 1
    return written


def _carve_validation(train_dir: Path, val_dir: Path, fraction: float) -> int:
    """Move a stratified slice of ``train_dir`` into ``val_dir``.

    Per class, so a rare class keeps representation in both splits, and by
    sorted filename rather than at random, so re-running the download twice
    produces the same split. The images of an earlier download into the same
    folder are in ``train_dir`` again: their copy in ``val_dir`` goes first, or
    one that this slice does not take would stay in both splits.
    """
    moved = 0
    for class_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        files = sorted(p for p in class_dir.iterdir() if p.is_file())
        target = val_dir / class_dir.name
        for path in files:
            (target / path.name).unlink(missing_ok=True)
        n = int(len(files) * fraction)
        if n == 0:
            continue
        target.mkdir(parents=True, exist_ok=True)
        for path in files[:n]:
            path.replace(target / path.name)
            moved += 1
    return moved


def _count_files(split_dir: Path) -> int:
    return sum(1 for path in split_dir.rglob("*") if path.is_file())


def download_torchvision(
    name: str,
    out_dir: str | Path,
    *,
    splits: tuple[str, ...] = ("train", "test"),
    limit: int | None = None,
    val_fraction: float = 0.2,
) -> DatasetDownloadResult:
    """Download a torchvision built-in dataset and materialize it as an ImageFolder.

    ``limit`` caps images per class per split (None = all). The raw download goes to
    a temp dir; only the materialized PNGs are kept under ``out_dir``.

    torchvision ships these datasets as train/test only, but every VisionForge
    task expects train/val/test — so a downloaded dataset used to land one
    split short and the picker reported "Faltando: validação" on what should be
    the smoothest possible first run. ``val_fraction`` carves the missing split
    out of train; set it to 0 to keep torchvision's original two.

    Raises:
        ValueError: if ``name`` is not a supported torchvision dataset.
    """
    key = name.lower()
    if key not in _TORCHVISION_DATASETS:
        raise ValueError(
            tr(
                "download.unknown_torchvision",
                name=name,
                available=", ".join(torchvision_datasets()),
            )
        )
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    import torchvision.datasets as tvd

    ds_cls = getattr(tvd, _TORCHVISION_DATASETS[key])
    out = Path(out_dir)
    split_counts: dict[str, int] = {}
    classes: list[str] = []
    total = 0

    with tempfile.TemporaryDirectory() as raw_root:
        for split in splits:
            ds = ds_cls(root=raw_root, train=(split == "train"), download=True)
            ds_classes = list(getattr(ds, "classes", []) or [])
            classes = ds_classes or classes
            count = _materialize(ds, _child(out, split), ds_classes, limit)
            split_counts[split] = count
            total += count
            logger.info("torchvision {} {}: {} images", key, split, count)

    if val_fraction > 0 and "train" in split_counts and "val" not in split_counts:
        moved = _carve_validation(out / "train", out / "val", val_fraction)
        if moved:
            # Counted on disk: the folder may hold an earlier download too.
            for split in ("train", "val"):
                split_counts[split] = _count_files(out / split)
            total = sum(split_counts.values())
            logger.info("torchvision {}: carved {} images into val", key, moved)

    return DatasetDownloadResult(
        provider="torchvision",
        dataset=key,
        out_dir=str(out.resolve()),
        total_images=total,
        splits=split_counts,
        classes=classes,
    )


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _require_images(root: Path, provider: str, dataset: str) -> None:
    """Fail when a finished download left no image behind.

    The provider reports its own success — Roboflow prints "export complete",
    Kaggle unzips without complaint — and we then counted zero and returned a
    result that looked fine. "0 images" in a log line next to a green outcome is
    the worst of both: nothing to act on, and no reason to distrust it.

    Raises:
        ValueError: naming the folder actually inspected, so the next step is
            to go look at it.
    """
    stray = sorted({f.suffix.lower() for f in root.rglob("*") if f.is_file()})
    text = tr("download.no_images", provider=provider, root=root, dataset=dataset)
    if stray:
        text += " " + tr("download.stray_extensions", extensions=", ".join(stray))
    raise ValueError(text)


def _count_images(root: Path) -> tuple[int, dict[str, int]]:
    """Count image files under ``root``, grouped by top-level subdir (split)."""
    total = 0
    splits: dict[str, int] = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        n = sum(1 for f in sub.rglob("*") if f.suffix.lower() in _IMAGE_EXTS)
        if n:
            splits[sub.name] = n
            total += n
    loose = sum(
        1 for f in root.iterdir() if f.is_file() and f.suffix.lower() in _IMAGE_EXTS
    )
    total += loose
    return total, splits


def _parse_roboflow_dataset(dataset: str) -> tuple[str, str, int | None]:
    """Pull ``workspace``, ``project`` and an optional version out of what was typed.

    The obvious thing to paste is the project URL from the browser, and the
    second most obvious is the path with its leading slash. Both used to survive
    the `"/" in dataset` check and then split into nonsense — a leading slash
    gave an empty workspace, a full URL gave `https:` — so Roboflow answered
    about a workspace nobody had asked for. Accepting all three forms is a few
    lines here and removes an error that reads as our bug.

    The version comes back too when the URL carried one, so pasting the URL
    fills the version field's job as well.

    Returns:
        ``(workspace, project, version_or_None)``.

    Raises:
        ValueError: when either half is missing after normalizing.
    """
    text = dataset.strip()
    for prefix in ("https://", "http://"):
        if text.lower().startswith(prefix):
            text = text[len(prefix) :]
            text = text.partition("/")[2]  # drop app.roboflow.com
            break
    parts = [p for p in text.split("/") if p]
    if len(parts) < 2:
        raise ValueError(tr("download.roboflow_format"))
    version: int | None = None
    if len(parts) >= 3 and parts[2].isdigit():
        version = int(parts[2])
    return parts[0], parts[1], version


def download_roboflow(
    dataset: str,
    out_dir: str | Path,
    *,
    api_key: str | None,
    version: int | None = None,
    dataset_format: str = "folder",
) -> DatasetDownloadResult:
    """Download a Roboflow dataset export into ``out_dir``.

    ``dataset`` is ``"workspace/project"``; ``dataset_format`` is the Roboflow export
    format ("folder" gives an ImageFolder-style classification layout, "yolov8" a
    detection layout, etc.). Counts the downloaded images per split.

    Raises:
        ValueError: if api_key/version are missing or ``dataset`` is malformed.
        ImportError: if ``roboflow`` is missing from the install.
    """
    if not api_key:
        raise ValueError(tr("download.roboflow_api_key"))
    workspace, project_name, url_version = _parse_roboflow_dataset(dataset)
    version = version if version is not None else url_version
    if version is None:
        raise ValueError(tr("download.roboflow_version"))
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - only on a damaged install
        raise ImportError(
            f"roboflow ships with VisionForge and is missing: "
            f"{missing_package_hint('roboflow')}"
        ) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    # `overwrite=True` is not a preference here, it is required. The client
    # returns early — writing nothing — when `location` already exists and the
    # flag is false, and we create that directory ourselves two lines up. So
    # every download silently did nothing: the server-side export ran and
    # logged "Version export complete", the extraction never happened, and the
    # result was an empty folder reported as success.
    project.version(version).download(dataset_format, location=str(out), overwrite=True)

    total, splits = _count_images(out)
    if total == 0:
        _require_images(out, "Roboflow", f"{dataset} v{version}")
    logger.info("roboflow {} v{}: {} images", dataset, version, total)
    return DatasetDownloadResult(
        provider="roboflow",
        dataset=f"{dataset}:v{version}",
        out_dir=str(out.resolve()),
        total_images=total,
        splits=splits,
        classes=[],
    )


def download_kaggle(dataset: str, out_dir: str | Path) -> DatasetDownloadResult:
    """Download and unzip a Kaggle dataset into ``out_dir``.

    ``dataset`` is ``"owner/dataset-slug"``. Authenticates with the API token
    from the Kaggle settings page, via ``KAGGLE_API_TOKEN`` or
    ``~/.kaggle/access_token``. Counts the extracted images.

    Raises:
        ValueError: if ``dataset`` is malformed or credentials are missing.
        ImportError: if ``kaggle`` is missing from the install.
    """
    if "/" not in dataset:
        raise ValueError(tr("download.kaggle_format"))

    # The kaggle client authenticates *at import time*, so the token has to be
    # in the environment before the import below — it cannot be an argument.
    #
    # It reads `KAGGLE_API_TOKEN` (or `~/.kaggle/access_token`). The old
    # `KAGGLE_USERNAME` + `KAGGLE_KEY` pair, which this function used to set,
    # appears *zero* times in the client as of 2.2.3 — Kaggle replaced it with
    # a single `KGAT_…` token and the pair is now silently ignored. Setting it
    # produced the confusing failure of a saved credential that authenticated
    # as nobody.
    stored = load_credential("kaggle")
    if stored and not os.environ.get("KAGGLE_API_TOKEN"):
        token = stored.strip()
        if ":" in token:
            raise ValueError(tr("download.kaggle_old_pair"))
        os.environ["KAGGLE_API_TOKEN"] = token

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover - only on a damaged install
        raise ImportError(
            f"kaggle ships with VisionForge and is missing: "
            f"{missing_package_hint('kaggle')}"
        ) from exc
    except OSError as exc:  # kaggle auto-authenticates on import; missing creds raise
        raise ValueError(tr("download.kaggle_no_credentials", error=exc)) from exc

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    try:
        api.authenticate()
    except OSError as exc:
        raise ValueError(tr("download.kaggle_no_credentials", error=exc)) from exc
    api.dataset_download_files(dataset, path=str(out), unzip=True)

    total, splits = _count_images(out)
    if total == 0:
        _require_images(out, "Kaggle", dataset)
    logger.info("kaggle {}: {} images", dataset, total)
    return DatasetDownloadResult(
        provider="kaggle",
        dataset=dataset,
        out_dir=str(out.resolve()),
        total_images=total,
        splits=splits,
        classes=[],
    )


def _hf_image_label_cols(features: Any) -> tuple[str | None, str | None, list[str]]:
    """Find the image + label columns of a Hugging Face dataset's features.

    Detects feature types by class name (``Image`` / ``ClassLabel``) to avoid a hard
    import of ``datasets`` types, with a fallback to the conventional column names.
    """
    image_col: str | None = None
    label_col: str | None = None
    class_names: list[str] = []
    for name, feat in features.items():
        type_name = type(feat).__name__
        if image_col is None and type_name == "Image":
            image_col = name
        if label_col is None and type_name == "ClassLabel":
            label_col = name
            class_names = list(getattr(feat, "names", []))
    if image_col is None and "image" in features:
        image_col = "image"
    if label_col is None and "label" in features:
        label_col = "label"
    return image_col, label_col, class_names


def _materialize_hf(
    split_ds: Any,
    split_dir: Path,
    image_col: str,
    label_col: str,
    class_names: list[str],
) -> int:
    """Write a Hugging Face split's ``(image, label)`` rows into an ImageFolder.

    A row without a label is left out: ``None``, or the negative id a
    ``ClassLabel`` uses for it (the Hub's unlabelled test splits).
    """
    written = 0
    unlabelled = 0
    for idx, example in enumerate(split_ds):
        image = example[image_col]
        label = example[label_col]
        if label is None or (class_names and isinstance(label, int) and label < 0):
            unlabelled += 1
            continue
        if class_names and isinstance(label, int) and label < len(class_names):
            name = class_names[label]
        else:
            name = str(label)
        name = str(name).replace("/", "_").replace(" ", "_")
        class_dir = _child(split_dir, name)
        class_dir.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(class_dir / f"{idx}.png")
        written += 1
    if unlabelled:
        logger.warning(
            "huggingface {}: {} images without a label were left out",
            split_dir.name,
            unlabelled,
        )
    return written


def _resolve_hf_revision(dataset: str, token: str | Literal[False] | None) -> str:
    """The commit SHA the dataset's default branch points at right now.

    ``load_dataset(id)`` follows ``main``, so the same id can yield different data
    next month. Pinning the SHA makes the download reproducible.

    Raises:
        ValueError: if the Hub does not answer or gives no SHA. The Hub's own
            message is dropped: it can carry the token, and falling back to
            ``main`` would defeat the pin.
    """
    from huggingface_hub import HfApi

    try:
        sha = HfApi().dataset_info(dataset, token=token).sha
    except Exception:  # noqa: BLE001 - any Hub failure means "not resolved"
        sha = None
    if not sha:
        raise ValueError(tr("download.hf_revision_failed", dataset=dataset))
    return str(sha)


def _write_source_sidecar(out: Path, result: DatasetDownloadResult) -> None:
    """Record provider, dataset and revision beside the data (never a credential)."""
    payload = {
        "provider": result.provider,
        "dataset": result.dataset,
        "revision": result.revision,
    }
    (out / SOURCE_SIDECAR).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def download_huggingface(
    dataset: str, out_dir: str | Path, *, token: str | Literal[False] | None = None
) -> DatasetDownloadResult:
    """Download a Hugging Face image dataset and materialize it as an ImageFolder.

    All splits the dataset provides are written to ``<out>/<split>/<class>/*.png``.

    Raises:
        ValueError: if the dataset has no image+label features to materialize,
            or no labelled image.
        ImportError: if ``datasets`` is missing from the install.
    """
    try:
        from datasets import load_dataset  # type: ignore[attr-defined]
    except ImportError as exc:  # pragma: no cover - only on a damaged install
        raise ImportError(
            f"datasets ships with VisionForge and is missing: "
            f"{missing_package_hint('datasets')}"
        ) from exc

    # Before anything is created: a dataset that cannot be pinned is not fetched.
    revision = _resolve_hf_revision(dataset, token)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = load_dataset(dataset, revision=revision, token=token)
    # DatasetDict is a dict of split->Dataset; a bare Dataset has no .items().
    split_map = dict(loaded.items()) if hasattr(loaded, "items") else {"train": loaded}

    first = next(iter(split_map.values()))
    image_col, label_col, class_names = _hf_image_label_cols(first.features)
    if image_col is None or label_col is None:
        raise ValueError(tr("download.hf_no_image_label", dataset=dataset))

    total = 0
    split_counts: dict[str, int] = {}
    # The Hub names the splits: every one is checked before any is written.
    split_dirs = {split: _child(out, str(split)) for split in split_map}
    for split, split_ds in split_map.items():
        count = _materialize_hf(
            split_ds, split_dirs[split], image_col, label_col, class_names
        )
        if count:
            split_counts[split] = count
        total += count
        logger.info("huggingface {} {}: {} images", dataset, split, count)
    if total == 0:
        _require_images(out, "Hugging Face", dataset)

    result = DatasetDownloadResult(
        provider="huggingface",
        dataset=dataset,
        out_dir=str(out.resolve()),
        total_images=total,
        splits=split_counts,
        classes=class_names,
        revision=revision,
    )
    _write_source_sidecar(out, result)
    return result


# Variables a provider's client reads a token from when none is passed.
# `HUGGING_FACE_HUB_TOKEN` is huggingface_hub's older name for `HF_TOKEN`.
_ENV_CREDENTIALS = ("KAGGLE_API_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def credentials_in_play(api_key: str | None, token: str | None) -> list[str]:
    """Every secret a failed download could have written into its own error.

    The request's own ``api_key``/``token``, every key saved on this machine, and
    the environment variables the clients fall back to: Kaggle's (the client reads
    it from there, and the saved token is copied into it) and Hugging Face's, which
    ``load_dataset(token=None)`` picks up on its own, so a request without a token
    can still be using one. Broader than "the provider that was used" on purpose:
    it costs nothing, and an error that names the wrong provider's key is still an
    error that leaks a key.

    Evaluated after the attempt, so a token ``download_kaggle`` just exported is
    included.
    """
    secrets = [api_key, token]
    secrets.extend(os.environ.get(name) for name in _ENV_CREDENTIALS)
    secrets.extend(load_credential(provider) for provider in PROVIDERS)
    return [s for s in secrets if s]


def _credential(provider: str, supplied: str | None) -> str | Literal[False] | None:
    """The key a download uses: the request's, else the one saved on this machine.

    On a server the saved key and the process's environment are the operator's,
    not the person's (ADR-219): only the request's own key is used, and with
    none ``False`` tells the client to send no token at all, where ``None``
    would let it pick one up from the environment.
    """
    if current_scope() is None:
        return resolve_credential(provider, supplied)
    text = (supplied or "").strip()
    return text or False


def download_dataset(
    provider: str,
    *,
    dataset: str,
    out_dir: str,
    splits: tuple[str, ...] = ("train", "test"),
    limit: int | None = None,
    **provider_kwargs: Any,
) -> DatasetDownloadResult:
    """Dispatch a one-shot download to the named provider.

    Raises:
        ValueError: for an unknown or not-yet-implemented provider.
    """
    if provider == "torchvision":
        return download_torchvision(dataset, out_dir, splits=splits, limit=limit)
    if provider == "roboflow":
        return download_roboflow(
            dataset,
            out_dir,
            # Falls back to the key saved for this user, so it is typed once.
            # An explicit value still wins, for a one-off key.
            api_key=_credential("roboflow", provider_kwargs.get("api_key")) or None,
            version=provider_kwargs.get("version"),
            dataset_format=provider_kwargs.get("dataset_format") or "folder",
        )
    if provider == "kaggle":
        if current_scope() is not None:
            raise ValueError(tr("server.kaggle_closed"))
        return download_kaggle(dataset, out_dir)
    if provider == "huggingface":
        return download_huggingface(
            dataset,
            out_dir,
            token=_credential("huggingface", provider_kwargs.get("token")),
        )
    raise ValueError(
        f"Unknown dataset provider '{provider}' "
        "(use torchvision / roboflow / kaggle / huggingface)."
    )


__all__ = [
    "DatasetDownloadResult",
    "credentials_in_play",
    "download_dataset",
    "download_huggingface",
    "download_kaggle",
    "download_roboflow",
    "download_torchvision",
    "torchvision_datasets",
]
