"""Record the VisionForge demo video: the real GUI, from the click to the result.

    python scripts/record_demo_video.py --dataset "datasets/Classification - flowers102"

It starts ``visionforge gui`` from this checkout on a free port, in a throwaway
work folder (``vf-demo-video`` at the drive root: the dataset path shows on
screen, so it is short and names no user) with a temporary
``VISIONFORGE_HOME``, trains five replicates on the GPU, and films the whole
path in English:

1. the Data step with the dataset loaded (also the first frame, the thumbnail);
2. a model, then the replicates strategy with several seeds;
3. training, with the curves drawing themselves (the wait is sped up);
4. the replicate set: mean and 95% confidence interval over the seeds;
5. Grad-CAM on images of one of those runs; the last frame holds for 2 s.

The browser half is ``frontend/scripts/record-demo-video.mjs`` (Playwright with
the installed Chrome; run ``npm ci`` in ``frontend`` first). It saves every
frame as a screenshot together with how long it stays on screen. This script
cuts them to 25 frames per second and writes, into ``--out``:

* ``visionforge-demo.mp4``: H.264, 1920x1080, no audio;
* ``visionforge-demo.gif``: 800 px wide, at most 10 MB;
* ``visionforge-demo.webm``: the same cut in VP9;
* ``visionforge-demo-frame-N-*.png``: one full-size still per scene;
* ``visionforge-demo-run.json``: the replicate summary the numbers on screen
  come from.

No ffmpeg is needed. Chrome encodes (WebCodecs for H.264, MediaRecorder for VP9,
``frontend/scripts/encode-demo-video.mjs``) and this file writes the MP4
container. Playwright's own ``recordVideo`` is not used: it needs a Playwright
ffmpeg build, and its screencast is softer than the screenshots.

The dataset must already be on disk, in the layout ``train/val/test`` with one
folder per class (Flowers-102 as prepared for ``docs/DATASETS.md``). A small
subset is copied: the first ``--classes`` classes, ``--per-split`` images each.
The pretrained weights of resnet18 must be in the torch cache (the server runs
``--offline``). The training uses the GPU for about a minute.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

try:  # run as `python scripts/record_demo_video.py`
    from capture_docs_images import free_port, remove_workspace, wait_health
except ImportError:  # imported as `scripts.record_demo_video`
    from scripts.capture_docs_images import free_port, remove_workspace, wait_health

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
RECORD_SCRIPT = FRONTEND / "scripts" / "record-demo-video.mjs"
ENCODE_SCRIPT = FRONTEND / "scripts" / "encode-demo-video.mjs"
WORKSPACE_NAME = "vf-demo-video"
BASENAME = "visionforge-demo"
FPS = 25
GIF_FPS = 12
GIF_MAX_BYTES = 10 * 1024 * 1024
STILL_NAMES = {
    "dataset": "1-dataset",
    "strategy": "2-model-and-replicates",
    "training": "3-training",
    "comparison": "4-mean-and-ci",
    "gradcam": "5-grad-cam",
}


def default_workspace() -> Path:
    """Short, user-free work folder: the drive root on Windows, else the temp dir."""
    if os.name == "nt":
        return Path(Path.cwd().anchor) / WORKSPACE_NAME
    return Path(tempfile.gettempdir()) / WORKSPACE_NAME


# --------------------------------------------------------------------- dataset


def build_dataset(
    source: Path, target: Path, classes: int, per_split: int
) -> list[str]:
    """Copy a small subset of an ImageFolder dataset; returns the class names.

    The first ``classes`` class folders (sorted) found in every split, and the
    first ``per_split`` images (sorted) of each. Nothing is changed in ``source``.
    """
    splits = ("train", "val", "test")
    for split in splits:
        if not (source / split).is_dir():
            raise SystemExit(f"{source / split} not found: expected train/val/test")
    names = sorted(
        set.intersection(
            *({p.name for p in (source / s).iterdir() if p.is_dir()} for s in splits)
        )
    )[:classes]
    if len(names) < classes:
        raise SystemExit(f"{source} has only {len(names)} classes in all splits")
    for split in splits:
        for name in names:
            images = sorted(p for p in (source / split / name).iterdir() if p.is_file())
            (target / split / name).mkdir(parents=True)
            for image in images[:per_split]:
                shutil.copy2(image, target / split / name / image.name)
    return names


# -------------------------------------------------------------------- timeline


def slots(frames: list[dict[str, object]], fps: int = FPS) -> list[int]:
    """The index of the screenshot shown at each 1/fps second of the video.

    A screenshot stays up for its ``dur`` ms; the training wait was filmed live
    and its frames carry the shorter, sped-up duration, so the cut is simply
    "the latest screenshot whose start is not after this tick".
    """
    starts: list[float] = []
    clock = 0.0
    for frame in frames:
        starts.append(clock)
        clock += float(frame["dur"])  # type: ignore[arg-type]
    count = round(clock * fps / 1000)
    out: list[int] = []
    at = 0
    for tick in range(count):
        t = tick * 1000 / fps
        while at + 1 < len(starts) and starts[at + 1] <= t + 1e-6:
            at += 1
        out.append(at)
    return out


def runs_of(
    order: list[int], frames: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Consecutive repeats of one screenshot, as ``{"file", "count"}``."""
    runs: list[dict[str, object]] = []
    for index in order:
        if runs and runs[-1]["index"] == index:
            runs[-1]["count"] = int(runs[-1]["count"]) + 1  # type: ignore[call-overload]
        else:
            runs.append({"index": index, "file": frames[index]["file"], "count": 1})
    return runs


# ------------------------------------------------------------------------- MP4


def _box(kind: bytes, *payload: bytes) -> bytes:
    body = b"".join(payload)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def _full(kind: bytes, flags: int, *payload: bytes) -> bytes:
    return _box(kind, struct.pack(">I", flags), *payload)


_MATRIX = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)


def mux_mp4(stream: bytes, meta: dict[str, object], out: Path) -> None:
    """Wrap the H.264 frames Chrome encoded into an MP4 (moov first, no audio).

    ``stream`` holds the frames one after the other, in length-prefixed (AVCC)
    form, ``meta`` their sizes, key flags and the avcC decoder configuration.
    """
    sizes: list[int] = list(meta["sizes"])  # type: ignore[call-overload]
    keys: list[int] = list(meta["keys"])  # type: ignore[call-overload]
    width, height, fps = int(meta["width"]), int(meta["height"]), int(meta["fps"])  # type: ignore[call-overload]
    avcc = base64.b64decode(str(meta["description"]))
    if sum(sizes) != len(stream):
        raise ValueError("the encoded frames do not add up to the stream")
    count = len(sizes)
    scale = fps * 1000  # media timescale; every frame lasts 1000 units
    movie_ms = count * 1000 // fps

    ftyp = _box(b"ftyp", b"isom", struct.pack(">I", 512), b"isomiso2avc1mp41")

    def moov(chunk_offset: int) -> bytes:
        mvhd = _full(
            b"mvhd",
            0,
            struct.pack(">IIII", 0, 0, 1000, movie_ms),
            struct.pack(">IH", 0x10000, 0x100),
            bytes(10),
            _MATRIX,
            bytes(24),
            struct.pack(">I", 2),
        )
        tkhd = _full(
            b"tkhd",
            3,
            struct.pack(">IIII", 0, 0, 1, 0),
            struct.pack(">I", movie_ms),
            bytes(8),
            struct.pack(">hhhH", 0, 0, 0, 0),
            _MATRIX,
            struct.pack(">II", width << 16, height << 16),
        )
        mdhd = _full(
            b"mdhd",
            0,
            struct.pack(">IIII", 0, 0, scale, count * 1000),
            struct.pack(">HH", 0x55C4, 0),
        )
        hdlr = _full(b"hdlr", 0, bytes(4), b"vide", bytes(12), b"VideoHandler\x00")
        vmhd = _full(b"vmhd", 1, bytes(8))
        dinf = _box(b"dinf", _full(b"dref", 0, struct.pack(">I", 1), _full(b"url ", 1)))
        avc1 = _box(
            b"avc1",
            bytes(6),
            struct.pack(">H", 1),
            bytes(16),
            struct.pack(">HH", width, height),
            struct.pack(">II", 0x480000, 0x480000),
            bytes(4),
            struct.pack(">H", 1),
            bytes(32),
            struct.pack(">Hh", 0x18, -1),
            _box(b"avcC", avcc),
        )
        stsd = _full(b"stsd", 0, struct.pack(">I", 1), avc1)
        stts = _full(b"stts", 0, struct.pack(">III", 1, count, 1000))
        key_numbers = [i + 1 for i, key in enumerate(keys) if key]
        stss = _full(
            b"stss",
            0,
            struct.pack(">I", len(key_numbers)),
            struct.pack(f">{len(key_numbers)}I", *key_numbers),
        )
        stsc = _full(b"stsc", 0, struct.pack(">IIII", 1, 1, count, 1))
        stsz = _full(
            b"stsz", 0, struct.pack(">II", 0, count), struct.pack(f">{count}I", *sizes)
        )
        stco = _full(b"stco", 0, struct.pack(">II", 1, chunk_offset))
        stbl = _box(b"stbl", stsd, stts, stss, stsc, stsz, stco)
        minf = _box(b"minf", vmhd, dinf, stbl)
        trak = _box(b"trak", tkhd, _box(b"mdia", mdhd, hdlr, minf))
        return _box(b"moov", mvhd, trak)

    head = len(ftyp) + len(moov(0))
    out.write_bytes(
        ftyp + moov(head + 8) + struct.pack(">I4s", 8 + len(stream), b"mdat") + stream
    )


# ------------------------------------------------------------------------- GIF


def make_gif(
    frames_dir: Path, frames: list[dict[str, object]], order: list[int], out: Path
) -> str:
    """A GIF of the same cut: one shared palette, repeats merged into one frame.

    Starts at 800 px and 12 fps and steps down until the file fits the limit;
    returns what it used.
    """
    for width, fps in ((800, GIF_FPS), (800, 10), (720, 10), (640, 10), (560, 8)):
        picks: list[int] = []
        for tick in range(0, len(order), 1):
            if tick * fps // FPS != (tick - 1) * fps // FPS or tick == 0:
                picks.append(order[tick])
        # Merge repeats: a frame that stays up keeps its time as one longer frame.
        merged: list[list[int]] = []
        for index in picks:
            if merged and merged[-1][0] == index:
                merged[-1][1] += 1
            else:
                merged.append([index, 1])
        height = round(width * 9 / 16)
        images = [
            Image.open(frames_dir / str(frames[i]["file"]))
            .convert("RGB")
            .resize((width, height), Image.Resampling.LANCZOS)
            for i, _ in merged
        ]
        # The palette must cover the photos of the last scene (heat maps), not only
        # the pale interface: half the sample comes from the last quarter.
        cut = len(images) * 3 // 4
        early, late = images[:cut], images[cut:]
        sample = (
            early[:: max(1, len(early) // 8)][:8] + late[:: max(1, len(late) // 8)][:8]
        )
        board = Image.new("RGB", (width, height * len(sample)))
        for row, image in enumerate(sample):
            board.paste(image, (0, row * height))
        palette = board.quantize(
            256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        paletted = [
            image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
            for image in images
        ]
        durations = [round(count * 1000 / fps) for _, count in merged]
        paletted[0].save(
            out,
            save_all=True,
            append_images=paletted[1:],
            duration=durations,
            loop=0,
            optimize=False,
        )
        if out.stat().st_size <= GIF_MAX_BYTES:
            return f"{width} px, {fps} fps"
    raise SystemExit(
        f"the GIF is still above {GIF_MAX_BYTES} bytes at the smallest size"
    )


# ------------------------------------------------------------------------ main


def run(cmd: list[str], **kwargs: object) -> None:
    subprocess.run(cmd, check=True, **kwargs)  # type: ignore[call-overload]


def record(
    args: argparse.Namespace, work: Path, frames_out: Path, node: str
) -> dict[str, object]:
    """Start the GUI, film it, stop it. Returns the replicate summary, if any."""
    source = Path(args.dataset)
    dataset = work / "datasets" / "flowers-demo"
    names = build_dataset(source, dataset, args.classes, args.per_split)
    gradcam = args.gradcam_class if args.gradcam_class in names else names[0]
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
        ),
        "VISIONFORGE_NO_BROWSER": "1",
    }
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    with tempfile.TemporaryDirectory(
        prefix="vf-demo-home-", ignore_cleanup_errors=True
    ) as home:
        env["VISIONFORGE_HOME"] = home
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "visionforge",
                "gui",
                "--port",
                str(port),
                "--no-browser",
                "--offline",
            ],
            cwd=work,
            env=env,
        )
        try:
            wait_health(base_url)
            command = [
                node,
                str(RECORD_SCRIPT),
                "--base-url", base_url,
                "--out", str(frames_out),
                # The path the server sees: forward slashes, which the GUI accepts on every system.
                "--dataset", dataset.as_posix(),
                "--gradcam-dir", (dataset / "test" / gradcam).as_posix(),
                "--seeds", str(args.seeds),
                "--epochs", str(args.epochs),
            ]  # fmt: skip
            if args.no_captions:
                command.append("--no-captions")
            run(command, cwd=FRONTEND)
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
    summaries = sorted(
        (work / "outputs" / "reports").glob("*/*/replicates_summary.json")
    )
    return json.loads(summaries[-1].read_text(encoding="utf-8")) if summaries else {}


def encode(node: str, mode: str, frames_dir: Path, plan: Path, out: Path) -> None:
    run(
        [
            node,
            str(ENCODE_SCRIPT),
            "--mode",
            mode,
            "--frames-dir",
            str(frames_dir),
            "--plan",
            str(plan),
            "--out",
            str(out),
        ],
        cwd=FRONTEND,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset", required=True, help="Flowers-102 as train/val/test class folders"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "demo-video")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="must not exist (default: vf-demo-video at the drive root)",
    )
    parser.add_argument("--classes", type=int, default=20)
    parser.add_argument(
        "--per-split", type=int, default=10, help="images per class and split"
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument(
        "--gradcam-class",
        default="class_008",
        help="test folder the Grad-CAM scene uses",
    )
    parser.add_argument(
        "--no-captions", action="store_true", help="film without the burned-in captions"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="hide the GPU from the server (slower)"
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="keep the screenshots next to the videos",
    )
    args = parser.parse_args(argv)

    node = shutil.which("node")
    if node is None:
        print("node not found on PATH", file=sys.stderr)
        return 2
    if not (FRONTEND / "node_modules" / "@playwright" / "test").is_dir():
        print("run `npm ci` in frontend first", file=sys.stderr)
        return 2
    work = args.workspace or default_workspace()
    if work.exists():
        # Never reuse or delete a folder this script did not create.
        print(f"{work} exists: remove it or pass --workspace", file=sys.stderr)
        return 2
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True)
    frames_out = work / "film"
    try:
        summary = record(args, work, frames_out, node)
        if summary:
            (out / f"{BASENAME}-run.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
        film = json.loads((frames_out / "frames.json").read_text(encoding="utf-8"))
        frames: list[dict[str, object]] = film["frames"]
        frames_dir = frames_out / "frames"
        order = slots(frames)
        runs = runs_of(order, frames)
        plan = frames_out / "plan.json"
        plan.write_text(
            json.dumps(
                {
                    "width": film["frameWidth"],
                    "height": film["frameHeight"],
                    "fps": FPS,
                    "runs": runs,
                }
            ),
            encoding="utf-8",
        )
        encoded = frames_out / "video.h264"
        encode(node, "h264", frames_dir, plan, encoded)
        mux_mp4(
            encoded.read_bytes(),
            json.loads(Path(f"{encoded}.json").read_text(encoding="utf-8")),
            out / f"{BASENAME}.mp4",
        )
        gif_used = make_gif(frames_dir, frames, order, out / f"{BASENAME}.gif")
        encode(node, "webm", frames_dir, plan, out / f"{BASENAME}.webm")
        for key, label in STILL_NAMES.items():
            index = film["stills"].get(key)
            if index is not None:
                Image.open(frames_dir / str(frames[index]["file"])).convert("RGB").save(
                    out / f"{BASENAME}-frame-{label}.png"
                )
        if args.keep_frames:
            shutil.copytree(frames_out, out / "film", dirs_exist_ok=True)
        print(
            f"video: {len(order) / FPS:.1f} s, {len(order)} frames at {FPS} fps; gif {gif_used}"
        )
        for path in sorted(out.glob(f"{BASENAME}*")):
            if path.is_file():
                print(f"  {path.name}: {path.stat().st_size / 1e6:.2f} MB")
    finally:
        remove_workspace(work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
