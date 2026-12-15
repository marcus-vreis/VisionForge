"""VisionForge CLI entry point."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from visionforge import __version__
from visionforge.cli_export import add_export_parser, run_export_command
from visionforge.cli_server import add_server_parser, run_server_command

# Map ExperimentConfig.block snake_case literals to BlockRegistry class names.
# A URL, not `user_tasks/README.md`: that file ships only in the source tree,
# and whoever runs `new-task` most likely installed from PyPI (ADR-058).
_TASK_GUIDE_URL = (
    "https://github.com/marcus-vreis/VisionForge/blob/main/docs/custom/TASKS.md"
)

_BLOCK_ALIASES: dict[str, str] = {
    "classification": "ClassificationBlock",
    "cross_validation": "CrossValidationBlock",
    "grid_search": "GridSearchBlock",
    "random_search": "RandomSearchBlock",
    "transfer_learning": "TransferLearningBlock",
    "model_comparison": "ModelComparisonBlock",
    "batch_prediction": "BatchPredictionBlock",
    "export_onnx": "ExportONNXBlock",
}


_RUN_EPILOG = """\
strategies (strategy.kind):
  replicates             train config once per seed; mean, 95% CI per metric
                         options: seeds [..] | n_replicates, metric
  replicated_comparison  train each variant on the same seeds; paired tests
                         options: variants {label: {dot.path: value}},
                         seeds | n_replicates, metric, alpha
  sweep                  grid/random/optuna search ranked on validation
                         (detection, regression, segmentation, anomaly)
                         options: search_space, mode, n_trials, seed, metric
  cv                     K-fold cross-validation (regression, segmentation)
                         options: n_folds, shuffle, fold_seed
  model_comparison       train each architecture once on one seed; ranking
                         (detection, regression, segmentation, anomaly)
                         options: model_names [..], metric

example:
  strategy:
    kind: replicates
    seeds: [0, 1, 2]
  config:
    task: regression
    name: reg_resnet18
    ...
"""


def _peek_task(config_path: Path) -> str:
    """Read just the ``task`` field from a YAML config (defaults to multiclass)."""
    import yaml

    with config_path.open(encoding="utf-8") as f:
        raw: Any = yaml.safe_load(f)
    if not isinstance(raw, dict):
        return "multiclass"
    return str(raw.get("task", "multiclass"))


def build_task_block(config_path: Path) -> tuple[Any, Any]:
    """Load a config and return ``(config, block)`` ready to run, dispatched by task.

    The standalone tasks (detection/regression/segmentation/anomaly) go to their
    own config loader + block; the classification family goes to
    ``ExperimentConfig`` + the ``BlockRegistry`` block named by ``config.block``.
    The block is ``setup()``-d but not run.

    Raises:
        ValueError: if the config's ``task`` is not recognized.
    """
    task = _peek_task(config_path)

    if task == "detection":
        from visionforge.blocks.detection import DetectionBlock
        from visionforge.utils.detection_config import load_detection_config

        config: Any = load_detection_config(config_path)
        block: Any = DetectionBlock()
    elif task == "regression":
        from visionforge.blocks.regression import RegressionBlock
        from visionforge.utils.regression_config import load_regression_config

        config = load_regression_config(config_path)
        block = RegressionBlock()
    elif task == "segmentation":
        from visionforge.blocks.segmentation import SegmentationBlock
        from visionforge.utils.segmentation_config import load_segmentation_config

        config = load_segmentation_config(config_path)
        block = SegmentationBlock()
    elif task == "anomaly":
        from visionforge.blocks.anomaly import AnomalyBlock
        from visionforge.utils.anomaly_config import load_anomaly_config

        config = load_anomaly_config(config_path)
        block = AnomalyBlock()
    elif task in ("binary", "multiclass"):
        import visionforge.blocks.batch_prediction  # noqa: F401
        import visionforge.blocks.classification  # noqa: F401
        import visionforge.blocks.cross_validation  # noqa: F401
        import visionforge.blocks.export_onnx  # noqa: F401
        import visionforge.blocks.grid_search  # noqa: F401
        import visionforge.blocks.model_comparison  # noqa: F401
        import visionforge.blocks.random_search  # noqa: F401
        import visionforge.blocks.transfer_learning  # noqa: F401
        from visionforge.blocks.registry import BlockRegistry
        from visionforge.utils.config import load_config

        config = load_config(config_path)
        registry = BlockRegistry.discover()
        block = registry[_BLOCK_ALIASES[config.block]]()
    else:
        raise ValueError(
            f"Unknown task '{task}'. Expected one of: binary, multiclass, "
            f"detection, regression, segmentation, anomaly."
        )

    block.setup(config)
    return config, block


def _bind_language_from_env() -> None:
    """Bind ``VISIONFORGE_LANG`` for the whole run, when it names a language (ADR-116).

    Without it the command line has no language: messages are Portuguese and the
    figures it saves are English. Under ``gui`` the page's own header rebinds a
    language on every request, so this changes nothing there.
    """
    from visionforge.utils.messages import lang_from_env, set_lang

    lang = lang_from_env(os.environ)
    if lang is not None:
        set_lang(lang)


def _parse_audit_splits(values: list[str] | None) -> dict[str, str] | None:
    """Parse unique NAME=PATH pairs for a dataset audit."""
    if not values:
        return None
    splits: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in splits:
            raise ValueError("Each split must be a unique NAME=PATH pair.")
        splits[name] = path
    return splits


def _run_audit_data_command(args: argparse.Namespace) -> None:
    """Audit a dataset and optionally save a new JSON report."""
    from visionforge.core.dataset_audit import audit_dataset

    splits = _parse_audit_splits(args.split)
    report = audit_dataset(
        args.root,
        splits,
        group_manifest=args.groups,
        strict_groups=args.strict_groups,
        near_duplicates=args.near_duplicates,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    if not report["ok"]:
        raise SystemExit(1)


def _run_bundle_command(args: argparse.Namespace) -> None:
    """Export an experiment bundle and print its path as JSON."""
    from visionforge.core.experiment_bundle import export_experiment_bundle

    path = export_experiment_bundle(args.run_dir, args.destination)
    print(json.dumps({"bundle": str(path)}, ensure_ascii=False))


def _run_verify_bundle_command(args: argparse.Namespace) -> None:
    """Verify a bundle and print the resulting JSON report."""
    from visionforge.core.experiment_bundle import verify_experiment_bundle

    print(
        json.dumps(verify_experiment_bundle(args.bundle), indent=2, ensure_ascii=False)
    )


def _one_line(exc: BaseException) -> str:
    """An error as one line: a config validation error spans several."""
    return " ".join(str(exc).split())


def _run_reproduce_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Re-train one seed of a verified bundle and print the comparison as JSON.

    A paired comparison re-trains every variant on that seed and is judged on
    the paired differences (ADR-260); a sweep re-trains its winner and reports
    the delta with no verdict (ADR-267); a K-fold re-runs on its recorded folds
    and is judged on its means (ADR-268). Exit 2 before any training when the
    bundle, its kind, the seed or the dataset cannot be reproduced; 1 when a
    training fails or a metric (a comparison: a difference) falls outside the
    recorded interval; 0 otherwise.
    """
    from visionforge.cli_strategies import reproduce_kfold, reproduce_runner_for
    from visionforge.core.reproduce import (
        exit_code,
        plan_reproduction,
        run_reproduction,
    )
    from visionforge.utils.logger import setup_logger

    try:
        plan = plan_reproduction(
            args.bundle, data=args.data, seed=args.seed, output=args.output
        )
    except (OSError, ValueError) as exc:
        parser.exit(2, f"visionforge: {_one_line(exc)}\n")
    # Logs and whatever a library prints go to stderr: stdout is the JSON alone.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            setup_logger(log_dir=args.output / "logs" if args.output else None)
        except OSError as exc:
            parser.exit(2, f"visionforge: {_one_line(exc)}\n")
        try:
            report = run_reproduction(plan, reproduce_runner_for, reproduce_kfold)
        except ValueError as exc:
            parser.exit(2, f"visionforge: {_one_line(exc)}\n")
        except RuntimeError as exc:
            parser.exit(1, f"visionforge: {_one_line(exc)}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    code = exit_code(report["verdict"])
    if code:
        raise SystemExit(code)


def _run_evidence_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Run read-only audits or explicit bundle exports with JSON output."""
    commands = {
        "audit-data": _run_audit_data_command,
        "bundle": _run_bundle_command,
    }
    command = commands.get(args.command, _run_verify_bundle_command)
    try:
        command(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"visionforge: {exc}\n")


def _run_selftest_command(args: argparse.Namespace) -> None:
    """Validate selections and run the self-test command."""
    import sys as _sys
    import tempfile

    from visionforge.utils.logger import logger
    from visionforge.utils.selftest import (
        STRATEGIES,
        TASKS,
        format_report,
        run_selftest,
    )

    tasks = TASKS if args.tasks == "all" else tuple(args.tasks.split(","))
    if args.quick:
        strategies: tuple[str, ...] = ("simple",)
    else:
        strategies = (
            STRATEGIES
            if args.strategies == "all"
            else tuple(args.strategies.split(","))
        )
    unknown = [t for t in tasks if t not in TASKS] + [
        s for s in strategies if s not in STRATEGIES
    ]
    if unknown:
        logger.error("Unknown task/strategy: {}", ", ".join(unknown))
        _sys.exit(2)

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="visionforge_selftest_"))
    logger.info("Self-test workdir: {}", workdir)
    outcomes = run_selftest(workdir, tasks=tasks, strategies=strategies)
    report = format_report(outcomes)
    print(f"\n{report}\n")  # noqa: T201 — the table IS the command's output

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps([vars(o) for o in outcomes], indent=2), encoding="utf-8"
        )
        logger.info("Wrote {}", args.json)

    _sys.exit(0 if all(o.status == "passed" for o in outcomes) else 1)


def _run_strategy_command(config_path: Path, parser: argparse.ArgumentParser) -> bool:
    """Run a strategy envelope (ADR-184); False when the YAML is a plain config.

    An invalid envelope, task or option exits with status 2 before any
    training; a job none of whose units produced a result exits with 1. A file
    that cannot be read is left to the plain path, which reports it as it
    always has.
    """
    from visionforge.cli_strategies import read_envelope, run_strategy
    from visionforge.utils.logger import logger

    try:
        envelope = read_envelope(config_path)
    except OSError:
        return False
    except ValueError as exc:
        parser.exit(2, f"visionforge: {exc}\n")
    if envelope is None:
        return False
    strategy, config = envelope
    try:
        logger.info(
            "Strategy: {} | task: {}",
            strategy["kind"],
            config.get("task", "multiclass"),
        )
        report = run_strategy(strategy, config)
    except ValueError as exc:
        parser.exit(2, f"visionforge: {exc}\n")
    except RuntimeError as exc:
        parser.exit(1, f"visionforge: {exc}\n")
    logger.success("Done. Report: {}", report["report_dir"])
    return True


def _use_utf8_console() -> None:
    """Make stdout and stderr UTF-8, before anything prints (``--help`` included).

    Windows consoles default to a legacy codepage (cp1252), which cannot encode
    the arrows and box characters the reports use. Without this,
    `visionforge selftest` crashed with a UnicodeEncodeError while printing a
    failure — the diagnostic command dying exactly when it found something. It
    runs before the parser is built: argparse prints ``--help`` and exits inside
    ``parse_args``, so a later call never reached it.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _add_offline_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "refuse every connection outside this computer and keep the SDKs "
            "offline (same as VISIONFORGE_OFFLINE=1)"
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the ``visionforge`` command-line parser with every subcommand."""
    parser = argparse.ArgumentParser(
        prog="visionforge",
        description="VisionForge — Computer Vision experimentation platform.",
    )
    # A bug report without a version is a bug report nobody can act on.
    parser.add_argument(
        "--version", action="version", version=f"visionforge {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser(
        "run",
        help="Run an experiment from YAML.",
        description=(
            "Run an experiment from YAML.\n\n"
            "A plain task config trains once (or runs its classification block).\n"
            "A YAML whose top level is 'strategy:' + 'config:' runs the same\n"
            "multi-run jobs as the GUI and writes their report (JSON, CSV,\n"
            "LaTeX table) and History entry. 'config' is the task config as is."
        ),
        epilog=_RUN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run_parser.add_argument("config", type=Path, help="path to .yaml config")
    _add_offline_flag(run_parser)

    gui_parser = subparsers.add_parser("gui", help="Start the VisionForge web GUI.")
    gui_parser.add_argument(
        "--host", default="127.0.0.1", help="bind host (default 127.0.0.1)"
    )
    gui_parser.add_argument(
        "--port", type=int, default=8000, help="bind port (default 8000)"
    )
    gui_parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "extra host name the server answers to, besides localhost (and, with "
            "a non-loopback --host, this machine's names and addresses); repeatable"
        ),
    )
    gui_parser.add_argument(
        "--server",
        action="store_true",
        help=(
            "serve several people behind a reverse proxy that signs them in "
            "(experimental, ADR-213); needs --trusted-proxy"
        ),
    )
    gui_parser.add_argument(
        "--trusted-proxy",
        action="append",
        default=[],
        metavar="ADDRESS",
        help=(
            "IP address or CIDR block of the login proxy, the only client "
            "answered in --server mode; repeatable"
        ),
    )
    gui_parser.add_argument(
        "--datasets-dir",
        action="append",
        default=[],
        metavar="FOLDER",
        help=(
            "folder of datasets every signed-in user may read in --server mode, "
            "besides their own; repeatable"
        ),
    )
    gui_parser.add_argument(
        "--quota-gb",
        type=float,
        default=None,
        metavar="GB",
        help=(
            "in --server mode, the most each person's folder may hold (runs and "
            "datasets); past it no new training or dataset starts until they "
            "delete runs. Default: no limit"
        ),
    )
    gui_parser.add_argument(
        "--max-actions",
        type=int,
        default=None,
        metavar="N",
        help=(
            "in --server mode, how many heavy actions (evaluating a run, "
            "downloading or auditing a dataset, publishing) run at once outside "
            "the queue; the next one is told the server is busy. Default: 2"
        ),
    )
    gui_parser.add_argument(
        "--max-upload-gb",
        type=float,
        default=None,
        metavar="GB",
        help=(
            "in --server mode, the largest .zip a person may send as a dataset "
            "in one upload. Default: 5"
        ),
    )
    gui_parser.add_argument(
        "--allow-user-code",
        action="store_true",
        help=(
            "in --server mode, let each person keep task files of their own. "
            "Their code is imported and run only in a job's process, so this "
            "needs VISIONFORGE_JOB_WRAPPER set to a command that confines it"
        ),
    )
    gui_parser.add_argument(
        "--max-queued",
        type=int,
        default=None,
        metavar="N",
        help=(
            "in --server mode, how many trainings each person may have waiting "
            "or running; the next one is refused until one ends. Default: 3"
        ),
    )
    gui_parser.add_argument(
        "--user-header",
        default="X-Forwarded-User",
        metavar="NAME",
        help=(
            "header in which the proxy names the signed-in user "
            "(default X-Forwarded-User)"
        ),
    )
    gui_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open a browser tab (used when an update restarts the GUI)",
    )
    gui_parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "check that the GUI can start (server imports, SPA build, /api/health, "
            "--host/--port free) and exit 0 or 1, without starting it"
        ),
    )
    gui_parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "with --check: also start the real server on an ephemeral 127.0.0.1 "
            "port, GET /api/health and stop it (never opens a browser)"
        ),
    )
    _add_offline_flag(gui_parser)

    doctor_parser = subparsers.add_parser(
        "doctor", help="Check the environment and recommend the correct torch wheel."
    )
    doctor_parser.add_argument(
        "--fix",
        action="store_true",
        help="Run the recommended install after prompting for confirmation.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as one JSON object (for scripts and bug reports). "
        "Cannot be combined with --fix.",
    )

    selftest_parser = subparsers.add_parser(
        "selftest",
        help="Check the install by training every task on generated data.",
    )
    selftest_parser.add_argument(
        "--tasks",
        default="all",
        help="comma-separated task keys, or 'all' (default): "
        "classification,regression,segmentation,anomaly,detection,custom",
    )
    selftest_parser.add_argument(
        "--strategies",
        default="all",
        help="comma-separated strategies, or 'all' (default): simple,cv,sweep,replicates",
    )
    selftest_parser.add_argument(
        "--quick",
        action="store_true",
        help="only the 'simple' strategy — a fast is-my-install-sane check",
    )
    selftest_parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="where datasets and outputs land (default: a temp dir, kept on failure)",
    )
    selftest_parser.add_argument(
        "--json", type=Path, default=None, help="also write the outcomes as JSON here"
    )

    newtask_parser = subparsers.add_parser(
        "new-task",
        help="Create a new task of your own under user_tasks/.",
    )
    newtask_parser.add_argument(
        "key", help="task key: lowercase letters/digits/underscores"
    )
    newtask_parser.add_argument(
        "--package",
        action="store_true",
        help="create user_tasks/<key>/task.py (room for assets) instead of a flat file",
    )
    newtask_parser.add_argument(
        "--force", action="store_true", help="overwrite an existing file"
    )

    audit_parser = subparsers.add_parser(
        "audit-data", help="Audit dataset splits without training."
    )
    audit_parser.add_argument("root", type=Path, help="dataset root")
    audit_parser.add_argument(
        "--split", action="append", help="split NAME=PATH; repeat for each split"
    )
    audit_parser.add_argument(
        "--groups", type=Path, help="path,group CSV relative to the dataset root"
    )
    audit_parser.add_argument(
        "--strict-groups", action="store_true", help="report groups crossing splits"
    )
    audit_parser.add_argument(
        "--near-duplicates",
        action="store_true",
        help="also decode every image and report visual near-copies across splits",
    )
    audit_parser.add_argument(
        "--json", type=Path, help="write a new JSON report (never overwrite)"
    )
    bundle_parser = subparsers.add_parser(
        "bundle", help="Export an experiment record with integrity hashes."
    )
    bundle_parser.add_argument("run_dir", type=Path)
    bundle_parser.add_argument("destination", type=Path)
    verify_parser = subparsers.add_parser(
        "verify-bundle", help="Verify an experiment record without extracting it."
    )
    verify_parser.add_argument("bundle", type=Path)
    reproduce_parser = subparsers.add_parser(
        "reproduce",
        help="Re-train one seed of a verified bundle and compare it with the record.",
    )
    reproduce_parser.add_argument("bundle", type=Path)
    reproduce_parser.add_argument(
        "--data",
        type=Path,
        metavar="DATASET_DIR",
        help="dataset to train on, in place of the path the bundle recorded",
    )
    reproduce_parser.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help=(
            "seed to train (a replicate group: one of its seeds; a paired "
            "comparison: one every variant finished; default: the first; a "
            "sweep or a K-fold: any seed, by default the recorded one)"
        ),
    )
    reproduce_parser.add_argument(
        "--output",
        type=Path,
        metavar="OUTPUTS_DIR",
        help="where the new run goes (default: the usual outputs folder)",
    )
    _add_offline_flag(reproduce_parser)
    add_export_parser(subparsers)
    add_server_parser(subparsers)
    return parser


def _run_new_task_command(args: argparse.Namespace) -> None:
    from visionforge.tasks.scaffold import scaffold_task
    from visionforge.utils.logger import logger

    try:
        target = scaffold_task(args.key, package=args.package, force=args.force)
    except (ValueError, FileExistsError) as exc:
        logger.error("{}", exc)
        sys.exit(1)
    logger.success("Task template created: {}", target)
    logger.info(
        "Next: edit the TODOs in {}, then `visionforge gui` — the "
        "'{}' tab appears automatically. Guide: {}",
        target,
        args.key,
        _TASK_GUIDE_URL,
    )


def _run_doctor_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    from visionforge.utils.doctor import _default_confirm, run_doctor

    if args.json and args.fix:
        parser.error("doctor: --json cannot be combined with --fix")
    sys.exit(
        run_doctor(fix=args.fix, confirm_fn=_default_confirm, json_output=args.json)
    )


def _run_gui_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.smoke and not args.check:
        parser.error("gui: --smoke only works together with --check")

    if args.check:
        from visionforge.gui.preflight import run_gui_check

        sys.exit(run_gui_check(args.host, args.port, smoke=args.smoke))

    from visionforge.gui.api.job_wrapper import JobWrapperError, wrapper_command
    from visionforge.gui.api.token_cipher import TokenKeyError, token_cipher
    from visionforge.gui.server import start_server
    from visionforge.gui.server_mode import ServerMode, ServerModeError

    try:
        # A key that cannot seal is refused here, before a person saves a token.
        token_cipher()
        if args.server:
            # A sandbox command that is not there would fail every job later.
            wrapper = wrapper_command()
            if args.allow_user_code and not wrapper:
                raise JobWrapperError(
                    "--allow-user-code needs VISIONFORGE_JOB_WRAPPER: a person's "
                    "code may only run behind the sandbox command the variable "
                    "names."
                )
        server_mode = ServerMode.from_options(
            enabled=args.server,
            trusted_proxies=args.trusted_proxy,
            user_header=args.user_header,
            datasets_dirs=args.datasets_dir,
            quota_gb=args.quota_gb,
            max_actions=args.max_actions,
            max_upload_gb=args.max_upload_gb,
            max_queued=args.max_queued,
            user_code=args.allow_user_code,
        )
    except (ServerModeError, TokenKeyError, JobWrapperError) as exc:
        parser.error(str(exc))

    # The updater relaunches with VISIONFORGE_NO_BROWSER rather than the flag:
    # the relaunch runs the *new* version, and an environment variable it does
    # not know is ignored where an unknown flag would stop it (ADR-120).
    quiet = args.no_browser or bool(os.environ.get("VISIONFORGE_NO_BROWSER"))
    start_server(
        host=args.host,
        port=args.port,
        open_browser=not quiet,
        allowed_hosts=args.allowed_host,
        server_mode=server_mode,
    )


def _run_run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from visionforge.utils.logger import logger

    logger.info("Loading config: {}", args.config)
    if _run_strategy_command(args.config, parser):
        return
    config, block = build_task_block(args.config)

    logger.info(
        "Experiment: {} | task: {} | block: {}",
        config.name,
        config.task,
        type(block).__name__,
    )
    logger.info("Running {}...", type(block).__name__)
    block.run()

    report = block.report()
    logger.success("Done. Report: {}", report)


def main() -> None:
    """Run a VisionForge experiment or start the GUI from the command line."""
    _use_utf8_console()
    from visionforge.utils.logger import setup_logger
    from visionforge.utils.third_party_privacy import (
        apply_env_opt_outs,
        apply_opt_outs,
        enable_offline_mode,
        offline_requested,
    )

    # Before any SDK is imported: they read their switches at import time.
    apply_env_opt_outs()

    parser = _build_parser()
    args = parser.parse_args()
    _bind_language_from_env()
    if getattr(args, "offline", False) or offline_requested():
        # Before apply_opt_outs imports ultralytics, which reads YOLO_OFFLINE.
        enable_offline_mode()
    if args.command not in {"gui", "server"}:
        # Imports ultralytics (~1.7 s) to switch its events off. The GUI imports
        # it only when a run needs it, and each of those imports does this first
        # (ADR-180, #258); the operator commands never import it.
        apply_opt_outs()

    if args.command in {"audit-data", "bundle", "verify-bundle"}:
        _run_evidence_command(args, parser)
        return

    if args.command == "reproduce":
        _run_reproduce_command(args, parser)
        return

    if args.command == "export":
        run_export_command(args, parser)
        return

    if args.command == "server":
        run_server_command(args, parser)
        return

    setup_logger()

    if args.command == "selftest":
        _run_selftest_command(args)  # always exits

    if args.command == "new-task":
        _run_new_task_command(args)
    elif args.command == "doctor":
        _run_doctor_command(args, parser)
    elif args.command == "gui":
        _run_gui_command(args, parser)
    elif args.command == "run":
        _run_run_command(args, parser)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
