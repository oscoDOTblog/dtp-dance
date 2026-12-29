"""flat-color: turn a dance video into flat colors, black shapes and thin lines."""

import argparse
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from video_core.masks import MaskStore, find_people, key_frames
from video_core.segment import Fast, Sam3
from video_core.shadows import ShadowFinder
from video_core.shots import find_shots
from video_core.track import Dancer, find_dancers, frames_with_masks, main_dancers
from video_core.video import Writer, open_clip, read_frames

from .cast import CastShadow
from .style import PALETTE, Color, Look, auto_black, clear_haze, draw


def main() -> None:
    args = _parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to pick up where it left off.")
    except (ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")


def run(args: argparse.Namespace) -> None:
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is missing. Install it with: brew install ffmpeg")
    timings: dict[str, float] = {}
    clip = open_clip(args.video, args.start, args.duration, args.fps)
    output = args.output or args.video.with_name(f"{args.video.stem}-flat.mp4")
    if output.resolve() == args.video.resolve():
        raise ValueError("The output would replace the original video. Pick another name with -o.")
    print(f"{clip.path.name}: {clip.width}x{clip.height} at {float(clip.fps):g} fps")

    with _timed(timings, "Find cuts"):
        shots = find_shots(read_frames(clip))
    if not shots:
        raise ValueError("No frames to read. Check --start and --duration.")

    # The fast model remembers earlier frames, so it needs all of them.
    every = 1 if args.fast else args.every
    settings = {"model": "fast"} if args.fast else {"model": Sam3.MODEL, "resolution": args.resolution, "every": every}
    store = MaskStore(clip, settings)
    keys = key_frames(shots, every)
    with _timed(timings, "Find people"):
        print(f"Finding people ({'fast model' if args.fast else 'SAM 3'})")
        load = Fast if args.fast else lambda: Sam3(args.resolution)
        if not find_people(clip, store, [k for shot in keys for k in shot], load):
            print("  Using saved results from an earlier run")

    dancers = find_dancers(store, keys)
    if not dancers:
        raise ValueError("No people found in this clip.")
    chosen = _choose(dancers, args.keep)
    preview = output.with_name(f"{output.stem}-dancers.jpg")
    cv2.imwrite(str(preview), cv2.cvtColor(_preview(store, dancers, chosen), cv2.COLOR_RGB2BGR))

    looks = _looks(store, [dancers[i] for i in chosen], len(shots), args)
    shadows = [None] * len(shots)
    if args.shadows:
        with _timed(timings, "Shadows"):
            shadows = [_shadow_finder(store, shot, frames) for shot, frames in enumerate(keys, 1)]
    with _timed(timings, "Draw"), Writer(output, clip) as writer:
        cast = [dancers[i] for i in chosen]
        casters = [CastShadow(store, d, float(clip.fps)) for d in cast] if args.fake_shadows else []
        played = frames_with_masks(read_frames(clip), keys, store, cast)
        for number, (shot, image, masks) in enumerate(played):
            people = list(masks.values())
            shadow = shadows[shot](image, people) if shadows[shot] else None
            if casters and masks:
                shadow = np.max([casters[i](mask, number) for i, mask in masks.items()], axis=0)
            writer.write(draw(image, people, looks[shot], shadow))

    print("\nTime taken")
    for step, seconds in timings.items():
        print(f"  {step:<12}{seconds:7.1f}s")
    print(f"\nVideo:   {output}\nDancers: {preview}")


def _choose(dancers: list[Dancer], keep: list[int] | None) -> list[int]:
    if keep is None:
        return main_dancers(dancers)
    unknown = [n for n in keep if not 1 <= n <= len(dancers)]
    if unknown:
        raise ValueError(f"No dancer number {unknown[0]}. This clip has 1 to {len(dancers)}.")
    return [n - 1 for n in keep]


def _looks(store: MaskStore, cast: list[Dancer], shots: int, args: argparse.Namespace) -> list[Look]:
    """One look per shot. A fixed cutoff for the whole shot keeps black areas from flickering."""
    palette = args.palette or PALETTE
    looks = []
    for shot in range(shots):
        cutoff = args.black
        if cutoff is None:
            pixels = [_brightness(store, d, f) for d in cast if d.shot == shot for f in list(d.labels)[::5]]
            cutoff = auto_black(np.concatenate(pixels)) if pixels else 0.0
        background, dancer = palette[shot % len(palette)]
        looks.append(Look(background, dancer, cutoff, args.lines))
        print(f"Shot {shot + 1}: black below brightness {cutoff:.0f}")
    return looks


def _shadow_finder(store: MaskStore, shot: int, frames: list[int]) -> ShadowFinder | None:
    finder = ShadowFinder(store, frames)
    if finder.camera_moves:
        print(f"Shot {shot}: no shadows, because the camera moves too much. Try --fake-shadows")
    elif not finder.has_shadows:
        print(f"Shot {shot}: no clear shadows found. Try --fake-shadows")
    return finder if finder.has_shadows else None


def _brightness(store: MaskStore, dancer: Dancer, frame: int) -> np.ndarray:
    gray = cv2.cvtColor(store.thumbnail(frame), cv2.COLOR_RGB2GRAY)
    person = _small_mask(store, dancer, frame, gray.shape)
    return clear_haze(gray, person)[person].astype(np.uint8)


def _small_mask(store: MaskStore, dancer: Dancer, frame: int, shape: tuple[int, int]) -> np.ndarray:
    mask = (store.labels(frame) == dancer.labels[frame]).astype(np.uint8)
    return cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _preview(store: MaskStore, dancers: list[Dancer], chosen: list[int]) -> np.ndarray:
    """One picture per shot, with everyone numbered. Green is kept, gray is left out."""
    rows = []
    for shot in sorted({d.shot for d in dancers}):
        cast = [(i, d) for i, d in enumerate(dancers) if d.shot == shot]
        frames = {f for _, d in cast for f in d.labels}
        best = max(sorted(frames), key=lambda f: sum(f in d.labels for _, d in cast))
        image = store.thumbnail(best)
        for i, dancer in cast:
            if best not in dancer.labels:
                continue
            color = (40, 200, 80) if i in chosen else (130, 130, 130)
            mask = _small_mask(store, dancer, best, image.shape[:2])
            image[mask] = (image[mask] * 0.5 + np.float32(color) * 0.5).astype(np.uint8)
            x, y, w, _ = cv2.boundingRect(mask.astype(np.uint8))
            for ink, width in (((0, 0, 0), 6), ((255, 255, 255), 2)):
                cv2.putText(image, str(i + 1), (x + w // 2 - 8, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, width, cv2.LINE_AA)
        rows.append(image)
    return np.vstack(rows)


@contextmanager
def _timed(timings: dict[str, float], step: str):
    started = time.perf_counter()
    yield
    timings[step] = time.perf_counter() - started


def _color(text: str) -> Color:
    digits = text.lstrip("#")
    if len(digits) != 6:
        raise ValueError
    return tuple(bytes.fromhex(digits))


def _palette(text: str) -> list[tuple[Color, Color]]:
    try:
        pairs = [tuple(_color(c) for c in pair.split(":")) for pair in text.split(",")]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("write pairs like ff3fb0:7030a8,3070f0:92d4f6") from None
    return pairs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="flat-color", description=__doc__.partition(": ")[2])
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="default: <video>-flat.mp4")
    parser.add_argument("--start", type=float, default=0.0, metavar="SECONDS")
    parser.add_argument("--duration", type=float, metavar="SECONDS")
    parser.add_argument("--fast", action="store_true", help="use the quick, rougher model instead of SAM 3")
    parser.add_argument("--keep", type=lambda t: [int(n) for n in t.split(",")], metavar="1,3",
                        help="dancers to keep, numbered as in the -dancers.jpg picture")  # fmt: skip
    parser.add_argument("--palette", type=_palette, metavar="BACKGROUND:DANCER,...",
                        help="hex colors; each shot takes the next pair")  # fmt: skip
    parser.add_argument("--black", type=float, metavar="0-255", help="paint anything darker than this black")
    parser.add_argument("--lines", type=float, default=1.0, metavar="THICKNESS", help="0 turns lines off")
    shadows = parser.add_mutually_exclusive_group()
    shadows.add_argument("--shadows", action="store_true", help="draw the real shadows on the floor")
    shadows.add_argument("--fake-shadows", action="store_true", help="invent a shadow from each dancer's shape")
    parser.add_argument("--every", type=int, default=2, metavar="N",
                        help="run SAM 3 on every Nth frame and fill in the rest (default 2)")  # fmt: skip
    parser.add_argument("--resolution", type=int, default=1008, choices=[672, 1008],
                        help="SAM 3 picture size; 672 is quicker and rougher")  # fmt: skip
    parser.add_argument("--fps", type=int, default=30, help="highest output frame rate (default 30)")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be 1 or more")
    return args
