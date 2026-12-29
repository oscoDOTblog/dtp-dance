"""Find people once per clip, and keep the result on disk.

Finding people is by far the slowest step. Each result is saved as soon as it is
ready, so restyling a clip is quick and a stopped run picks up where it left off.

A result is a label image: 0 is background, 1 is the first person, 2 the second...
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .segment import CACHE_DIR, Segmenter
from .video import Clip, read_frames

THUMBNAIL_WIDTH = 480

# Called after each frame with: frames done, frames to do, seconds so far, frame number.
Progress = Callable[[int, int, float, int], None]


class MaskStore:
    def __init__(self, clip: Clip, settings: dict, root: Path = CACHE_DIR / "masks"):
        stat = clip.path.stat()
        identity = [
            str(clip.path.resolve()), stat.st_size, stat.st_mtime_ns, clip.width, clip.height,
            str(clip.fps), clip.start, clip.duration, settings,
        ]  # fmt: skip
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        self.folder = root / f"{clip.path.stem}-{key}"
        self.folder.mkdir(parents=True, exist_ok=True)

    def has(self, frame: int) -> bool:
        return self._labels(frame).exists() and self._thumbnail(frame).exists()

    def save(self, frame: int, image: np.ndarray, masks: list[np.ndarray]) -> None:
        labels = np.zeros(image.shape[:2], np.uint8)
        # Paint the best match last, so it wins where people overlap.
        for number, mask in reversed(list(enumerate(masks[:255], 1))):
            labels[mask] = number
        height = round(image.shape[0] * THUMBNAIL_WIDTH / image.shape[1])
        small = cv2.resize(image, (THUMBNAIL_WIDTH, height), interpolation=cv2.INTER_AREA)
        _write(self._thumbnail(frame), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        _write(self._labels(frame), labels)

    def labels(self, frame: int) -> np.ndarray:
        return cv2.imread(str(self._labels(frame)), cv2.IMREAD_GRAYSCALE)

    def thumbnail(self, frame: int) -> np.ndarray:
        """A small RGB copy of the frame."""
        return cv2.cvtColor(cv2.imread(str(self._thumbnail(frame))), cv2.COLOR_BGR2RGB)

    def _labels(self, frame: int) -> Path:
        return self.folder / f"{frame:06d}.png"

    def _thumbnail(self, frame: int) -> Path:
        return self.folder / f"{frame:06d}.jpg"


def _write(path: Path, image: np.ndarray) -> None:
    # Write then rename, so stopping midway never leaves half a file.
    partial = path.with_stem(path.stem + "-partial")
    cv2.imwrite(str(partial), image)
    partial.rename(path)


def key_frames(shots: list[range], every: int) -> list[list[int]]:
    """Which frames to run the model on, per shot. Always includes a shot's first and last."""
    return [sorted({*shot[::every], shot[-1]}) for shot in shots]


def find_people(
    clip: Clip,
    store: MaskStore,
    frames: list[int],
    load: Callable[[], Segmenter],
    report: Progress | None = None,
) -> int:
    """Run the model on every listed frame that has no saved result. Returns how many it ran.

    To stop early, raise from `report`. Finished frames stay saved.
    """
    todo = {frame for frame in frames if not store.has(frame)}
    if not todo:
        return 0
    segmenter = load()
    done, started = 0, time.perf_counter()
    frames_read = read_frames(clip)
    try:
        for number, image in enumerate(frames_read):
            if number not in todo:
                continue
            store.save(number, image, segmenter(image))
            done += 1
            if report:
                report(done, len(todo), time.perf_counter() - started, number)
            if done == len(todo):
                break
    finally:
        frames_read.close()
    return done


def print_progress() -> Progress:
    """Print a line for the first frame, the last, and about every ten seconds."""
    last = 0.0

    def report(done: int, total: int, elapsed: float, _frame: int) -> None:
        nonlocal last
        if done == 1 or done == total or elapsed - last >= 10:
            last = elapsed
            each = elapsed / done
            print(f"  {done}/{total} frames, {each:.2f}s each, about {_clock(each * (total - done))} left", flush=True)

    return report


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}m{int(seconds) % 60:02d}s"
