"""Find camera cuts."""

from collections.abc import Iterable

import cv2
import numpy as np

# A cut must change the picture a lot (0-255 scale), and much more than the frames
# around it. The second rule keeps fast dancing from counting as a cut.
MIN_CHANGE = 25.0
MIN_RATIO = 3.0


def find_shots(frames: Iterable[np.ndarray]) -> list[range]:
    """Split frames into shots. Returns one range of frame numbers per shot."""
    changes = []
    previous = None
    for frame in frames:
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        changes.append(0.0 if previous is None else float(np.abs(small - previous).mean()))
        previous = small

    starts = [0]
    for i in range(1, len(changes)):
        nearby = changes[max(1, i - 3) : i] + changes[i + 1 : i + 4]
        usual = float(np.mean(nearby)) if nearby else 0.0
        if changes[i] >= MIN_CHANGE and changes[i] >= MIN_RATIO * usual:
            starts.append(i)
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(changes)]) if b > a]
