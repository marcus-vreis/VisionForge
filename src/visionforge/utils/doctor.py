"""Environment diagnostics: detect GPU/driver and recommend the correct torch wheel."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import distribution
from pathlib import Path
from typing import TypedDict

from visionforge.utils.cuda import mps_available

# The PyPI distribution name, which is NOT the import name: plain `visionforge`
# on PyPI belongs to an unrelated project.
_DIST_NAME = "visionforge-studio"

# Supported wheel tags in ascending CUDA capability order.
# Each entry is (min_driver_major*10 + min_driver_minor, tag).
# Rule: pick the highest tag whose threshold is <= driver CUDA (in major*10+minor space).
# driver < 12.0 or None → cpu; 12.0..12.7 → cu126; 12.8..12.9 → cu128; 13.0+ → cu130.
# A CUDA 12.0–12.5 driver takes cu126 through CUDA's minor version
# compatibility (any 12.x runtime on a 12.x driver, 525.60+). The cu118, cu121
# and cu124 extras are gone: their indexes stopped at torch 2.7.1/2.5.1/2.6.0,
# below every security fix, including a critical one in torch.load (ADR-209).
#
# cu128 matters beyond "newer is nicer": RTX 50-series (Blackwell) is compute
# capability 12.0, and no wheel before cu128 ships an sm_120 kernel. On those
# cards an earlier build imports fine and reports the GPU, then fails at the
# first kernel launch — the exact silent-misconfiguration this module exists
# to prevent.
_WHEEL_THRESHOLDS: list[tuple[int, str]] = [
    (120, "cu126"),
    (128, "cu128"),
    (130, "cu130"),
]

_INDEX_BASE = "https://download.pytorch.org/whl"


class TorchProbe(TypedDict):
    """Result of probing whether torch is importable and CUDA-enabled."""

    importable: bool
    version: str
    cuda_available: bool
    # The CUDA the installed wheel was *built* against (torch.version.cuda),
    # which is what names the wheel — not the driver's CUDA.
    cuda_build: str | None


class PythonCheck(TypedDict):
    """Result of checking whether the running Python meets the project minimum."""

    version: str
    ok: bool


def detect_driver_cuda() -> str | None:
    """Run nvidia-smi and return the driver CUDA version string, or None on failure."""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None

    if result.returncode != 0:
        return None

    # Driver 6xx renamed the header field to "CUDA UMD Version" (and added a
    # separate KMD one). Matching only the old spelling made every recent driver
    # look like no GPU at all, which recommended the CPU wheel on a CUDA machine.
    match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+\.\d+)", result.stdout)
    if not match:
        return None

    return match.group(1)


def select_wheel_tag(driver_cuda: str | None) -> str:
    """Map a driver CUDA version string (e.g. '12.4') to the nearest wheel tag.

    Returns 'cpu' when driver_cuda is None or below the minimum supported version.
    """
    if driver_cuda is None:
        return "cpu"

    try:
        major, minor = driver_cuda.split(".", 1)
        driver_int = int(major) * 10 + int(minor)
    except (ValueError, AttributeError):
        return "cpu"

    # Walk thresholds in reverse; return the first tag whose threshold ≤ driver.
    selected = "cpu"
    for threshold, tag in _WHEEL_THRESHOLDS:
        if driver_int >= threshold:
            selected = tag
    return selected


def _cuda_int(version: str | None) -> int | None:
    """``"12.8"`` → ``128``, the same scale as `_WHEEL_THRESHOLDS`; None if unreadable."""
    if not version:
        return None
    try:
        major, minor = version.split(".")[:2]
        return int(major) * 10 + int(minor)
    except ValueError:
        return None


def installed_from_source() -> bool:
    """True when this install points at a checkout (``pip install -e .``).

    Editable installs record a ``direct_url.json`` with ``dir_info.editable``.
    Anything else — a wheel from PyPI — has no source tree to install from, so
    telling that user to run ``pip install -e ".[cpu]"`` would fail.

    The metadata alone is not enough: with ``src`` on ``sys.path`` (``uvicorn
    --app-dir src``) a stale ``src/*.egg-info`` is found first and has no
    ``direct_url.json``. Where the imported package actually lives decides too.
    """
    return _editable_metadata() or package_in_checkout()


def package_in_checkout(package_dir: Path | None = None) -> bool:
    """True when the ``visionforge`` package sits in this project's ``src`` layout."""
    if package_dir is None:
        package_dir = Path(__file__).resolve().parent.parent
    if package_dir.parent.name != "src":
        return False
    pyproject = package_dir.parent.parent / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return False
    return re.search(rf'^name\s*=\s*"{re.escape(_DIST_NAME)}"', text, re.M) is not None


def checkout_version(package_dir: Path | None = None) -> str | None:
    """The version in this checkout's ``pyproject.toml``, or None outside a checkout.

    The installed metadata is frozen at ``pip install -e .`` time, so after a pull
    or a bump it names an older release and the GUI would announce an update to
    a version the checkout already is. The pyproject is what the code runs as.
    """
    if package_dir is None:
        package_dir = Path(__file__).resolve().parent.parent
    if not package_in_checkout(package_dir):
        return None
    try:
        text = (package_dir.parent.parent / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    except OSError:
        return None
    found = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return found.group(1) if found else None


def _editable_metadata() -> bool:
    """The installed metadata says this is an editable install."""
    try:
        raw = distribution(_DIST_NAME).read_text("direct_url.json")
    except Exception:  # noqa: BLE001 - absent metadata just means "not editable"
        return False
    if not raw:
        return False
    try:
        info = json.loads(raw)
    except ValueError:
        return False
    return bool(info.get("dir_info", {}).get("editable"))


def missing_package_hint(package: str) -> str:
    """What to run when a bundled dependency turns out to be missing.

    Since ADR-106 these ship with the package, so an ImportError means the
    install is damaged or partial — not that an extra was skipped. Telling
    someone to "add the optional extra" would send them looking for a flag that
    no longer exists.

    An editable checkout reinstalls from the source tree, a wheel install from
    the distribution name — `pip install -e .` only works inside a checkout.
    """
    if installed_from_source():
        return f'pip install -e "." --force-reinstall  (missing: {package})'
    return f'pip install --force-reinstall "{_DIST_NAME}"  (missing: {package})'


def ultralytics_installed() -> bool:
    """Whether ``ultralytics`` is importable.

    It ships with the package (ADR-243), so False means a damaged install.
    ``find_spec`` instead of an import: importing ultralytics costs ~1.7 s and
    the submit check asks this. A ``None`` in ``sys.modules`` (how tests block
    an import) reads as absent too.
    """
    return importlib.util.find_spec("ultralytics") is not None


def ultralytics_missing_message() -> str:
    """Why an Ultralytics run cannot start, and the reinstall line that fixes it."""
    from visionforge.utils.messages import tr

    return tr(
        "detection.ultralytics_missing", command=missing_package_hint("ultralytics")
    )


def build_install_command(tag: str) -> tuple[list[str], str]:
    """Return the commands that put the ``tag`` build of torch in place, and its index.

    Only torch and torchvision — the package itself is already installed, that
    is how doctor is running. And two steps, because since ADR-106 there is
    always a torch here already: `ultralytics` and `timm` pull one from PyPI on
    the first install, and on Windows PyPI only carries CPU builds. Asking pip to install
    `visionforge-studio[cu128]` against the CUDA index then changed nothing —
    the CPU torch already satisfies `torch>=2.3`, so pip printed "Requirement
    already satisfied" and stopped (ADR-107).

    `--upgrade` does not rescue it either: the CUDA index trails PyPI (2.11+cu128
    against 2.14+cpu when this was written), so the CUDA build looks *older* and
    pip keeps what is installed. Removing the CPU build first is what leaves the
    CUDA index as the only candidate.
    """
    url = f"{_INDEX_BASE}/{tag}"
    return (
        [
            "pip uninstall -y torch torchvision",
            f"pip install torch torchvision --index-url {url}",
        ],
        url,
    )


def torch_swap_steps(tag: str) -> list[list[str]]:
    """The argv lists `--fix` runs, aimed at *this* interpreter's environment.

    `sys.executable -m pip`, not whatever `pip` is first on PATH: with the venv
    not activated, that is another Python and the install lands where nothing
    will import it. An environment made by `uv venv` has no pip at all, so there
    the same two steps go through `uv pip --python`.
    """
    url = f"{_INDEX_BASE}/{tag}"
    uv = shutil.which("uv")
    if importlib.util.find_spec("pip") is None and uv:
        target = ["--python", sys.executable]
        return [
            [uv, "pip", "uninstall", "torch", "torchvision", *target],
            [uv, "pip", "install", "torch", "torchvision", "--index-url", url, *target],
        ]
    pip = [sys.executable, "-m", "pip"]
    return [
        [*pip, "uninstall", "-y", "torch", "torchvision"],
        [*pip, "install", "torch", "torchvision", "--index-url", url],
    ]


def probe_torch() -> TorchProbe:
    """Check whether torch is importable and whether CUDA is available.

    Uses importlib to avoid a hard import at module top so CI (no torch) stays clean.
    """
    if importlib.util.find_spec("torch") is None:
        return TorchProbe(
            importable=False,
            version="unknown",
            cuda_available=False,
            cuda_build=None,
        )

    try:
        import torch  # noqa: PLC0415

        return TorchProbe(
            importable=True,
            version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            cuda_build=torch.version.cuda,
        )
    except Exception:  # noqa: BLE001
        return TorchProbe(
            importable=False,
            version="unknown",
            cuda_available=False,
            cuda_build=None,
        )


# The oldest interpreter the package installs on; kept equal to pyproject's
# requires-python by a test, so the doctor never approves a Python pip refuses.
MIN_PYTHON: tuple[int, int] = (3, 12)


def check_python() -> PythonCheck:
    """Report current Python version and whether it meets ``MIN_PYTHON``."""
    # Index by position so the function also works when tests patch version_info
    # with a plain tuple (patch.object replaces the namedtuple with a tuple).
    vi = sys.version_info
    major, minor, micro = vi[0], vi[1], vi[2]
    version = f"{major}.{minor}.{micro}"
    ok = (major, minor) >= MIN_PYTHON
    return PythonCheck(version=version, ok=ok)


def _default_confirm(prompt: str) -> bool:
    """Prompt the user for y/N and return True only on an explicit 'y'."""
    answer = input(prompt).strip().lower()
    return answer == "y"


def _run_install(tag: str) -> int:
    """Replace this environment's torch with the ``tag`` build; returns the exit code.

    The uninstall's exit code is not the answer — removing a torch that is not
    there is fine. The install's is.
    """
    uninstall, install = torch_swap_steps(tag)
    print("  $ " + " ".join(uninstall))
    subprocess.run(uninstall, check=False)
    print("  $ " + " ".join(install))
    return subprocess.run(install, check=False).returncode


def _gpu_hidden(on_cuda: bool) -> bool:
    """CUDA_VISIBLE_DEVICES is empty or -1 and torch sees no GPU."""
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    return not on_cuda and value is not None and value.strip() in {"", "-1"}


def _report_hidden_gpu(on_cuda: bool) -> None:
    """Name CUDA_VISIBLE_DEVICES when it is set to nothing or to -1 and torch
    sees no GPU.

    Either value can hide every card from torch, so doctor would otherwise report
    a missing GPU without saying that the variable, not the machine, is the
    cause. Only "can": on Windows an empty value hides nothing, and naming it
    while torch runs on the GPU would blame the wrong thing.
    """
    from visionforge.utils.messages import tr

    if _gpu_hidden(on_cuda):
        value = os.environ["CUDA_VISIBLE_DEVICES"]
        print(f"[WARN] {tr('doctor.gpu_hidden', value=value)}")


def _torch_issue(torch_info: TorchProbe, driver_cuda: str | None) -> str | None:
    """Name the torch problem this machine has, or None when there is none.

    One rule for the human report and ``--json``, so the two cannot disagree
    about the verdict (and therefore the exit code).
    """
    if not torch_info["importable"]:
        return "torch-missing"
    if driver_cuda and not torch_info["cuda_available"]:
        return "torch-cuda-mismatch"
    return None


def _report_torch_issues(
    torch_info: TorchProbe,
    driver_cuda: str | None,
    steps: str,
    issues: list[str],
    *,
    mps: bool = False,
    hidden: bool = False,
) -> None:
    """Print torch diagnostics and collect missing or mismatched installs.

    ``hidden`` is the answer of :func:`_right_torch_hidden`.
    """
    from visionforge.utils.messages import tr

    if not torch_info["importable"]:
        # Not an INFO: torch is what trains. Reporting "environment looks good"
        # while the one required dependency is missing sends a new user off to
        # discover it on their first run instead of here.
        print(
            "[FAIL] torch is not installed — nothing can train yet.\n"
            "       Install the build for this machine (or run "
            "`visionforge doctor --fix`):\n"
            f"{steps}"
        )
        issues.append("torch-missing")
    else:
        cuda_ok = torch_info["cuda_available"]
        torch_marker = "OK" if cuda_ok or mps else "WARN"
        mps_note = "  mps_available=True" if mps else ""
        print(
            f"[{torch_marker}] torch {torch_info['version']}  "
            f"cuda_available={cuda_ok}{mps_note}"
        )

        # Flag the silent-failure case: GPU driver present but CPU-only torch wheel.
        # This is exactly the misconfiguration ADR-005/ADR-042 targets.
        if _torch_issue(torch_info, driver_cuda) != "torch-cuda-mismatch":
            return
        if hidden:
            print(f"[FAIL] {tr('doctor.hidden_torch_fail')}")
        else:
            print(
                "[FAIL] GPU driver detected but torch.cuda.is_available() is False.\n"
                "       You have a CPU-only torch on a CUDA machine — training\n"
                "       would run, slowly, on the CPU. Reinstall torch from the\n"
                "       CUDA index to fix this mismatch (`visionforge doctor "
                "--fix` does both):\n"
                f"{steps}"
            )
        issues.append("torch-cuda-mismatch")


def _build_meets(torch_info: TorchProbe, tag: str) -> bool:
    """The installed torch is a CUDA build at least as new as the ``tag`` one."""
    installed_build = _cuda_int(torch_info["cuda_build"])
    wanted_build = _cuda_int(tag[2:4] + "." + tag[4:]) if tag.startswith("cu") else None
    return (
        installed_build is not None
        and wanted_build is not None
        and installed_build >= wanted_build
    )


def _keep_installed_torch(
    torch_info: TorchProbe, driver_cuda: str | None, tag: str, torch_says_cuda: bool
) -> bool:
    """Keep a usable CUDA build when it meets the driver recommendation."""
    return torch_says_cuda and (not driver_cuda or _build_meets(torch_info, tag))


def _right_torch_hidden(torch_info: TorchProbe, tag: str) -> bool:
    """The build suits the driver and CUDA_VISIBLE_DEVICES keeps it off the GPU.

    Replacing that torch would download the same build and change nothing.
    """
    return (
        torch_info["importable"]
        and _gpu_hidden(torch_info["cuda_available"])
        and _build_meets(torch_info, tag)
    )


def _report_python_version(issues: list[str]) -> None:
    """Print the Python version and collect unsupported-version issues."""
    py = check_python()
    py_marker = "OK" if py["ok"] else "FAIL"
    print(f"[{py_marker}] Python {py['version']}", end="")
    if not py["ok"]:
        print(f"  (requires >={MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
        issues.append("python-version")
    else:
        print()


def _report_workspace() -> None:
    """Show resolved custom model and task locations and discovery counts."""
    print()
    print(f"  Working directory: {Path.cwd()}")
    for label, folder in (
        ("Custom models", "user_models"),
        ("Custom tasks", "user_tasks"),
    ):
        path = Path(folder)
        if path.is_dir():
            n = len(list(path.glob("*.py"))) + len(list(path.glob("*/task.py")))
            print(f"  {label:17}: {path.resolve()}  ({n} found)")
        else:
            print(f"  {label:17}: {path.resolve()}  (create it to add your own)")


def _report_gpu(
    torch_info: TorchProbe, driver_cuda: str | None, on_cuda: bool, on_mps: bool
) -> None:
    """Say which GPU, if any, this machine can train on."""
    if driver_cuda:
        print(f"[OK] CUDA driver version: {driver_cuda}")
        if select_wheel_tag(driver_cuda) == "cpu":
            # No CUDA 11 extra is left (ADR-209): say why the GPU goes unused.
            print(
                f"[WARN] CUDA driver {driver_cuda} is older than CUDA 12: no GPU build "
                "of torch is offered for it. Update the NVIDIA driver to 525.60 or "
                "newer (527.41 on Windows) to train on this GPU."
            )
    elif on_cuda:
        print(
            "[OK] GPU usable via torch "
            f"(CUDA build {torch_info['cuda_build']}); nvidia-smi not on PATH"
        )
    elif on_mps:
        print("[OK] Apple GPU usable via torch (MPS, experimental)")
    else:
        print("[INFO] No CUDA-capable GPU detected (nvidia-smi not found or failed)")
    _report_hidden_gpu(on_cuda)


def _print_keep_install(version: str, on_mps_only: bool, hidden: bool) -> None:
    """Tell the user why the installed torch stays."""
    from visionforge.utils.messages import tr

    print("  Recommended wheel: keep the current install")
    if hidden:
        reason = tr("doctor.hidden_torch_reason", version=version)
        print(f"  Reason           : {reason}")
        return
    where = "the Apple GPU (MPS)" if on_mps_only else "GPU"
    print(f"  Reason           : torch {version} already runs on {where}")


def _print_install_commands(tag: str, commands: list[str]) -> None:
    """Show the wheel this machine should run and how to install it."""
    print(f"  Recommended wheel: {tag}")
    print("  Install commands :")
    for line in commands:
        print(f"    {line}")


def _offer_fix(
    tag: str,
    commands: list[str],
    already_working: bool,
    hidden: bool,
    confirm_fn: Callable[[str], bool],
) -> int:
    """Offer the install, never over a torch that already drives the GPU.

    On a Mac the "recommended" wheel would be the CPU one. Nor over a right one
    that CUDA_VISIBLE_DEVICES keeps off the GPU (``hidden``).

    Returns:
        The install's exit code; 0 when nothing ran.
    """
    from visionforge.utils.messages import tr

    if hidden:
        print(f"\n{tr('doctor.hidden_torch_no_fix')}")
        return 0
    if already_working:
        print("\nNothing to fix: torch already runs on the GPU.")
        return 0
    prompt = (
        f"\nReplace torch with the {tag} build now? This runs:\n"
        + "\n".join(f"  {line}" for line in commands)
        + "\n[y/N] "
    )
    return _run_install(tag) if confirm_fn(prompt) else 0


def _workspace_facts() -> dict[str, object]:
    """Resolved custom model/task folders and counts, as the report prints them."""
    facts: dict[str, object] = {"working_directory": str(Path.cwd())}
    for key, folder in (
        ("custom_models", "user_models"),
        ("custom_tasks", "user_tasks"),
    ):
        path = Path(folder)
        exists = path.is_dir()
        count = (
            len(list(path.glob("*.py"))) + len(list(path.glob("*/task.py")))
            if exists
            else 0
        )
        facts[key] = {"path": str(path.resolve()), "exists": exists, "found": count}
    return facts


def collect_report() -> dict[str, object]:
    """Gather the facts the human report shows, as one JSON-serialisable dict.

    Makes the same probes and applies the same rules as :func:`run_doctor`, but
    prints nothing. ``ok`` is the verdict, so ``0 if ok else 1`` is the exit code.
    """
    from visionforge import __version__

    py = check_python()
    torch_info = probe_torch()
    driver_cuda = detect_driver_cuda()
    on_cuda = torch_info["importable"] and torch_info["cuda_available"]
    on_mps = torch_info["importable"] and mps_available()
    tag = select_wheel_tag(driver_cuda)
    keep = (
        on_mps
        or _keep_installed_torch(torch_info, driver_cuda, tag, on_cuda)
        or _right_torch_hidden(torch_info, tag)
    )
    commands, _index_url = build_install_command(tag)

    issues: list[str] = []
    if not py["ok"]:
        issues.append("python-version")
    torch_issue = _torch_issue(torch_info, driver_cuda)
    if torch_issue:
        issues.append(torch_issue)

    return {
        "schema_version": 1,
        "visionforge_version": __version__,
        "platform": sys.platform,
        "python": {
            "version": py["version"],
            "ok": py["ok"],
            "minimum": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        },
        "torch": {
            "importable": torch_info["importable"],
            "version": torch_info["version"] if torch_info["importable"] else None,
            "cuda_available": torch_info["cuda_available"],
            "cuda_build": torch_info["cuda_build"],
            "mps_available": on_mps,
        },
        "gpu": {
            "driver_cuda": driver_cuda,
            "cuda_visible_devices_hides_gpu": _gpu_hidden(on_cuda),
        },
        "recommendation": {
            "wheel": "keep" if keep else tag,
            "keep_current_install": keep,
            "install_commands": [] if keep else commands,
        },
        "workspace": _workspace_facts(),
        "checks": [
            {"name": "python", "status": "ok" if py["ok"] else "fail"},
            {"name": "torch", "status": "fail" if torch_issue else "ok"},
        ],
        "issues": issues,
        "ok": not issues,
    }


def _run_doctor_json() -> int:
    """Print :func:`collect_report` as the only thing on stdout."""
    import contextlib

    # Anything a probe prints (torch import chatter) goes to stderr, so stdout
    # stays one JSON document a script or an issue template can parse.
    with contextlib.redirect_stdout(sys.stderr):
        report = collect_report()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def run_doctor(
    fix: bool = False,
    confirm_fn: Callable[[str], bool] = _default_confirm,
    json_output: bool = False,
) -> int:
    """Run the full environment diagnostic, print a report, and optionally install.

    Args:
        fix: When True, prompt the user and run the recommended install on confirmation.
        confirm_fn: Callable that receives a prompt string and returns True for 'yes'.
            Injected so tests can control it without shelling out.
        json_output: Print one JSON object instead of the report. Never combined
            with ``fix`` (the install prompts would corrupt stdout).

    Returns:
        0 if everything looks good, 1 if any issue was detected or the install
        that ``fix`` ran failed.
    """
    from visionforge.utils.messages import tr

    if json_output:
        if fix:
            raise ValueError("json_output cannot be combined with fix")
        return _run_doctor_json()

    issues: list[str] = []

    _report_python_version(issues)

    # --- GPU / driver ---
    # Probe torch first: a working CUDA build is stronger evidence of a usable
    # GPU than nvidia-smi, which is simply absent from PATH on plenty of
    # machines. Recommending the CPU wheel to someone whose GPU already works
    # is the worst answer doctor can give, and it used to give it.
    torch_info = probe_torch()
    driver_cuda = detect_driver_cuda()
    torch_says_cuda = torch_info["importable"] and torch_info["cuda_available"]
    # Apple Silicon: PyPI's macOS torch drives the GPU through Metal, with no
    # CUDA and no nvidia-smi, so nothing above would ever say "GPU" (ADR-192).
    torch_says_mps = torch_info["importable"] and mps_available()

    _report_gpu(torch_info, driver_cuda, torch_says_cuda, torch_says_mps)

    # --- Wheel recommendation (always shown — this is doctor's primary value) ---
    tag = select_wheel_tag(driver_cuda)
    # "Runs on GPU" alone is not enough to keep an install: an older CUDA build on
    # an RTX 50 imports, reports the GPU, and fails at the first kernel. What
    # settles it is the build — as new as the one this driver calls for, keep it.
    # This matters more since ADR-107, because the fix now *uninstalls* torch;
    # printing that to someone whose setup is already right would be sabotage.
    already_working = torch_says_mps or _keep_installed_torch(
        torch_info, driver_cuda, tag, torch_says_cuda
    )
    hidden = not already_working and _right_torch_hidden(torch_info, tag)
    commands, _index_url = build_install_command(tag)
    steps = "\n".join(f"         {line}" for line in commands)
    print()
    if already_working or hidden:
        on_mps_only = torch_says_mps and not torch_says_cuda
        _print_keep_install(torch_info["version"], on_mps_only, hidden)
    else:
        _print_install_commands(tag, commands)
    print()

    _report_torch_issues(
        torch_info, driver_cuda, steps, issues, mps=torch_says_mps, hidden=hidden
    )

    # --- Workspace ---
    # Custom models and tasks are picked up from folders *relative to the
    # working directory*, which works but is invisible: a pip-installed user
    # has no repo to look at, and running from a different folder silently
    # loses them. Printing the resolved paths turns that into something you
    # can see and act on.
    _report_workspace()

    # --- Verdict ---
    print()
    if issues:
        print(f"[FAIL] Verdict: {len(issues)} issue(s) found — see above.")
        exit_code = 1
    else:
        print("[OK]   Verdict: environment looks good.")
        exit_code = 0

    # --- Optional install ---
    if fix and _offer_fix(tag, commands, already_working, hidden, confirm_fn) != 0:
        # The uninstall came first, so a torch that worked may be gone.
        print(f"\n[FAIL] {tr('doctor.fix_failed')}")
        exit_code = 1

    return exit_code
