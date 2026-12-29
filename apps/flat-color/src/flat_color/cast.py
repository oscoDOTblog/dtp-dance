"""Invent a shadow from a dancer's own shape, for clips where the real one is faint or missing."""

import cv2
import numpy as np
from video_core.masks import MaskStore
from video_core.track import Dancer

LENGTH = 0.3  # how far the shadow reaches up or down the frame, as a share of the dancer's height
LEAN = 0.8  # how far it leans to the side
OVERLAP = 0.025  # start a little above the soles, so the shadow touches the feet
SMOOTH_SECONDS = 0.1


class CastShadow:
    def __init__(self, store: MaskStore, dancer: Dancer, fps: float):
        self._frames = sorted(dancer.labels)
        boxes = []
        for frame in self._frames:
            mask = store.labels(frame) == dancer.labels[frame]
            boxes.append(cv2.boundingRect(mask.astype(np.uint8)))
        x, y, w, h = np.array(boxes, float).T
        height, width = mask.shape
        tall = float(np.median(h))

        # Always start at the lower foot. Averaged over a few frames, so the shadow doesn't jitter.
        soles = y + h - OVERLAP * tall
        times = np.array(self._frames) / fps
        self._floor = []
        for i, time in enumerate(times):
            # The same number of frames either side, or the ends of a clip would drift.
            reach = min(i, len(times) - 1 - i, int((np.abs(times - time) <= SMOOTH_SECONDS).sum()) // 2)
            self._floor.append(soles[i - reach : i + reach + 1].mean() / height)

        # Fall toward the side with more room, and behind the dancer if there is none in front.
        self._side = 1 if np.median(x + w / 2) < width / 2 else -1
        room = height - float(np.median(y + h))
        self._down = 1 if room > 0.6 * LENGTH * tall else -1

    def __call__(self, mask: np.ndarray, frame: int) -> np.ndarray:
        # Kept as a share of the height, so it also fits smaller previews.
        floor = float(np.interp(frame, self._frames, self._floor)) * mask.shape[0]
        lean, drop = self._side * LEAN, self._down * LENGTH
        flatten = np.float32([[1, -lean, lean * floor], [0, -drop, floor * (1 + drop)]])
        return cv2.warpAffine(mask, flatten, mask.shape[::-1], flags=cv2.INTER_LINEAR)
