"""Re-cut the demo video: opening card, fast set-up, cursor removed.

Input is a folder of ``<n>.jpg`` frames, one per 1/25 s, of the video that
``record_demo_video.py`` produced (decode the MP4 into it), plus a 1920x1080
PNG of the opening card (see ``docs/dev/demo-video.md``). Nothing is recorded
again, so ``visionforge-demo-run.json`` still describes the training on screen.

The cut (indices are frames of the source video):

* opening card for 36 frames, then a short cross-fade into the Data step;
* Data step, frames 27-49 as filmed;
* Strategy / 5 seeds (134-176) and Review / TRAIN click (177-203) at 1.5x;
* everything from the training sheet on (204-end) as filmed, with the
  mouse pointer that rests over the curves painted out.

Usage::

    python scripts/compose_demo_cut.py --source <frames> --card card.png \
        --out <dir> [--work <dir>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from record_demo_video import (
        BASENAME,
        FPS,
        encode,
        make_gif,
        mux_mp4,
        runs_of,
    )
except ImportError:  # imported as `scripts.compose_demo_cut`
    from scripts.record_demo_video import (
        BASENAME,
        FPS,
        encode,
        make_gif,
        mux_mp4,
        runs_of,
    )

CARD_HOLD = 36
CARD_FADE = 8
DATASET = (27, 49)
STRATEGY = (134, 176)
REVIEW = (177, 203)
TRAINING_FROM = 204
SPEEDUP = 1.5
# Where the pointer rests over the curves (1920x1080 frames) and when.
CURSOR_BOX = (562, 474, 606, 518)  # x0, y0, x1, y1
CURSOR_FRAMES = range(226, 320)
STILLS: dict[str, int | str] = {
    "1-opening": "card",
    "2-dataset": 45,
    "3-replicates": 160,
    "4-training": 300,
    "5-mean-and-ci": 380,
    "6-grad-cam": -1,
}


def fast(first: int, last: int) -> list[int]:
    """Source frames first..last played ``SPEEDUP`` times faster."""
    out: list[int] = []
    k = 0
    while (idx := round(first + k * SPEEDUP)) <= last:
        out.append(idx)
        k += 1
    return out


def remove_cursor(img: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = CURSOR_BOX
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = 255
    return cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)


def compose(
    source: Path, card: Path, work: Path
) -> tuple[list[dict[str, object]], list[int], dict[str, int]]:
    frames_dir = work / "frames"
    frames_dir.mkdir(parents=True)
    last_source = max(int(p.stem) for p in source.glob("*.jpg"))
    frames: list[dict[str, object]] = []
    order: list[int] = []
    stills: dict[str, int] = {}
    cache: dict[object, int] = {}

    def add(key: object, img: np.ndarray, repeat: int = 1) -> int:
        if key not in cache:
            name = f"{len(frames):05d}.jpg"
            cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append({"file": name, "dur": 1000 / FPS})
            cache[key] = len(frames) - 1
        order.extend([cache[key]] * repeat)
        return cache[key]

    def src(n: int) -> np.ndarray:
        img = cv2.imread(str(source / f"{n}.jpg"))
        return remove_cursor(img) if n in CURSOR_FRAMES else img

    card_img = cv2.imread(str(card))
    stills["1-opening"] = add("card", card_img, CARD_HOLD)
    first = src(DATASET[0])
    for k in range(CARD_FADE):
        a = (k + 1) / (CARD_FADE + 1)
        add(("fade", k), cv2.addWeighted(card_img, 1 - a, first, a, 0))
    seq = (
        list(range(DATASET[0], DATASET[1] + 1))
        + fast(*STRATEGY)
        + fast(*REVIEW)
        + list(range(TRAINING_FROM, last_source + 1))
    )
    for n in seq:
        add(n, src(n))
    for label, still in STILLS.items():
        if isinstance(still, int):
            stills[label] = cache[last_source if still == -1 else still]
    return frames, order, stills


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="new folder")
    args = parser.parse_args(argv)
    node = shutil.which("node")
    if node is None:
        print("node not found on PATH", file=sys.stderr)
        return 2
    if args.work.exists():
        print(f"{args.work} exists: pass a new --work", file=sys.stderr)
        return 2
    args.work.mkdir(parents=True)
    args.out.mkdir(parents=True, exist_ok=True)
    frames, order, stills = compose(args.source, args.card, args.work)
    frames_dir = args.work / "frames"
    plan = args.work / "plan.json"
    plan.write_text(
        json.dumps(
            {"width": 1920, "height": 1080, "fps": FPS, "runs": runs_of(order, frames)}
        ),
        encoding="utf-8",
    )
    encoded = args.work / "video.h264"
    encode(node, "h264", frames_dir, plan, encoded)
    mux_mp4(
        encoded.read_bytes(),
        json.loads(Path(f"{encoded}.json").read_text(encoding="utf-8")),
        args.out / f"{BASENAME}.mp4",
    )
    gif_used = make_gif(frames_dir, frames, order, args.out / f"{BASENAME}.gif")
    encode(node, "webm", frames_dir, plan, args.out / f"{BASENAME}.webm")
    for label, index in stills.items():
        Image.open(frames_dir / str(frames[index]["file"])).convert("RGB").save(
            args.out / f"{BASENAME}-frame-{label}.png"
        )
    print(f"video: {len(order) / FPS:.1f} s, {len(order)} frames; gif {gif_used}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
