"""Find the shadows dancers cast, by comparing each frame with the empty floor.

A shadow makes the floor darker without changing its color. To know how bright the
empty floor is, we look at the same spot in many frames and take one of its brightest
moments. That needs no model, only a camera that stays roughly in place. Small
hand-held movement is lined up first.

Someone who dances in place keeps part of the floor dark the whole time. So we start
from the parts that do change, learn what the floor looks like there with and without
the shadow, and use that to find the parts that never change.
"""

import cv2
import numpy as np

from .masks import MaskStore

MAX_SAMPLES = 40
BRIGHT_MOMENT = 0.9  # how far up the sorted brightness of a spot to look
# How much darker than the empty floor. "Slightly" counts only when joined to "clearly".
SLIGHTLY_DARKER = 0.07
CLEARLY_DARKER = 0.12
MAX_COLOR_CHANGE = 0.035
MIN_PRESENCE = 0.4  # a shot needs shadows this often; less is more likely noise than a shadow
ALWAYS_DARK = 0.6  # share of the time a spot is in shadow before we distrust its brightness

STILL = np.float32([[1, 0, 0], [0, 1, 0]])


class ShadowFinder:
    """Finds shadows in one shot. Works on small pictures, since shadows have soft edges."""

    def __init__(self, store: MaskStore, key_frames: list[int]):
        step = max(1, -(-len(key_frames) // MAX_SAMPLES))
        frames = key_frames[::step]
        middle = frames[len(frames) // 2]
        self._reference = store.thumbnail(middle)
        self._reference_people = self._people(store.labels(middle))

        pictures, visible, people = [], [], []
        for frame in frames:
            picture = store.thumbnail(frame)
            labels = store.labels(frame)
            move = self._line_up(picture, self._people(labels))
            if move is None:
                continue
            size = picture.shape[1::-1]
            body = cv2.resize((labels > 0).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
            body = cv2.warpAffine(body, move, size, flags=cv2.INTER_NEAREST) > 0
            inside = cv2.warpAffine(np.ones(body.shape, np.uint8), move, size, flags=cv2.INTER_NEAREST) > 0
            seen = inside & ~_grow(body, 3)
            picture = cv2.warpAffine(picture, move, size)
            pictures.append(self._match_exposure(picture, seen))
            visible.append(seen)
            people.append(body)
        self.camera_moves = len(pictures) < 0.7 * len(frames)
        self._last_move = STILL
        self._floor, self._known = _brightest(np.stack(pictures), np.stack(visible))
        self._brighten_always_dark(pictures, visible, people)

    def __call__(self, image: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
        """Return the shadow as a mask from 0 to 1, given the masks of everyone to include."""
        height, width = self._reference.shape[:2]
        everyone = np.zeros((height, width), bool)
        for mask in masks:
            everyone |= cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) > 0.3
        if not self.has_shadows or not everyone.any():
            return np.zeros(image.shape[:2], np.float32)

        small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        near = _grow(everyone, 3)
        move = self._line_up(small, near)
        if move is None:
            move = self._last_move
        self._last_move = move
        back = cv2.invertAffineTransform(move)
        floor = cv2.warpAffine(self._floor, back, (width, height), borderMode=cv2.BORDER_REPLICATE)
        known = self._known.astype(np.uint8)
        known = cv2.warpAffine(known, back, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0

        shadow = _darker_floor(small, floor, known & ~near, everyone)
        # Close the thin gap left around the feet.
        shadow |= _grow(shadow, 5) & near
        shadow = _tidy(shadow)
        soft = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 1.2)
        return cv2.resize(soft, image.shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def _brighten_always_dark(self, pictures: list, visible: list, people: list) -> None:
        """Find floor that is in shadow most of the time, and fill in how it looks without."""
        times_dark = np.zeros(self._known.shape, np.float32)
        found = 0
        for picture, seen, body in zip(pictures, visible, people):
            certain = _darker_floor(picture, self._floor, seen, body)
            times_dark += _spread(certain, picture, self._floor, seen)
            found += certain.any()
        self.has_shadows = not self.camera_moves and found >= MIN_PRESENCE * len(pictures)
        share = times_dark / np.maximum(np.sum(visible, axis=0), 1)
        dark = _grow(share > ALWAYS_DARK, 3)
        fill = dark | ~self._known
        self._floor = cv2.inpaint(self._floor, fill.astype(np.uint8), 5, cv2.INPAINT_TELEA)

    def _people(self, labels: np.ndarray) -> np.ndarray:
        size = self._reference.shape[1::-1]
        return _grow(cv2.resize((labels > 0).astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0, 3)

    def _line_up(self, picture: np.ndarray, people: np.ndarray) -> np.ndarray | None:
        """How to move this picture onto the reference. None if the camera went somewhere else."""
        a, b = (cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in (picture, self._reference))
        points = cv2.goodFeaturesToTrack(a, 200, 0.01, 8, mask=(~people).astype(np.uint8))
        if points is None or len(points) < 12:
            return STILL  # a plain wall and floor: nothing to compare, so assume it is still
        found, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(31, 31))
        ok = ok.ravel() > 0
        if ok.sum() < 12:
            return None
        move, inliers = cv2.estimateAffinePartial2D(points[ok], found[ok], ransacReprojThreshold=1.5)
        if move is None or inliers.mean() < 0.4:
            return None
        height, width = a.shape
        corners = np.float32([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]])
        shift = np.abs(corners @ (move - STILL).T).max()
        return None if shift > 0.15 * max(height, width) else move

    def _match_exposure(self, picture: np.ndarray, seen: np.ndarray) -> np.ndarray:
        shared = seen & ~self._reference_people
        if not shared.any():
            return picture
        gain = np.median((self._reference[shared].sum(1) + 1.0) / (picture[shared].sum(1) + 1.0))
        return cv2.convertScaleAbs(picture, alpha=float(np.clip(gain, 0.5, 2)))


def _brightest(pictures: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each spot, a bright moment among the pictures where no person covers it."""
    count = visible.sum(0)
    values = np.sort(np.where(visible[..., None], pictures, 0), axis=0)
    index = len(pictures) - count + np.floor(BRIGHT_MOMENT * np.maximum(count - 1, 0)).astype(int)
    index = np.minimum(index, len(pictures) - 1)
    return np.take_along_axis(values, np.broadcast_to(index[None, ..., None], (1, *index.shape, 3)), 0)[0], count > 0


def _darker_floor(picture: np.ndarray, floor: np.ndarray, open_floor: np.ndarray, people: np.ndarray) -> np.ndarray:
    """Floor near someone's feet that is darker than usual, but the same color."""
    now, usual = _smooth(picture), _smooth(floor)
    light = now.sum(2) / usual.sum(2)
    color_change = np.abs(now / now.sum(2, keepdims=True) - usual / usual.sum(2, keepdims=True)).max(2)
    noise = 0.0
    if open_floor.any() and people.any():
        light /= np.median(light[open_floor])
        noise = 1.48 * float(np.median(np.abs(light[open_floor] - 1)))
    slightly = light < 1 - max(SLIGHTLY_DARKER, 3 * noise)
    clearly = light < 1 - max(CLEARLY_DARKER, 5 * noise)
    possible = (open_floor & slightly & (color_change < MAX_COLOR_CHANGE)).astype(np.uint8)
    possible = cv2.morphologyEx(possible, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    shadow = _cast_by(possible, clearly, people)
    if not (shadow & clearly).any():
        return shadow
    # Shadows fade at the edge. Draw the line halfway between lit floor and full shadow.
    depth = 1 - float(np.median(light[shadow & clearly]))
    return shadow & (light < 1 - depth / 2)


def _spread(certain: np.ndarray, picture: np.ndarray, floor: np.ndarray, open_floor: np.ndarray) -> np.ndarray:
    """Extend a shadow over joined floor that looks more like nearby shadow than nearby lit floor."""
    if not certain.any():
        return certain
    now, usual = _smooth(picture), _smooth(floor)
    weight = certain.astype(np.float32)
    reach = _nearby(weight)
    shaded = _nearby(now * weight[..., None]) / (reach[..., None] + 1e-6)
    lit = _nearby(usual * weight[..., None]) / (reach[..., None] + 1e-6)
    alike = np.abs(now - shaded).sum(2) < 0.8 * np.abs(now - lit).sum(2)
    area = (alike & open_floor & (reach > 0.02)) | certain
    _, labels = cv2.connectedComponents(area.astype(np.uint8))
    return np.isin(labels, np.unique(labels[certain]))


def _nearby(values: np.ndarray) -> np.ndarray:
    """Average over a wide area. Done on a smaller picture, which looks the same and is quicker."""
    size = values.shape[1::-1]
    small = cv2.resize(values, (size[0] // 4, size[1] // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 5), size, interpolation=cv2.INTER_LINEAR)


def _tidy(shadow: np.ndarray) -> np.ndarray:
    """Round off ragged edges, and drop holes and islands too small to read as a shape."""
    rounded = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 2.5) > 0.45
    for wanted in (True, False):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((rounded == wanted).astype(np.uint8))
        small = stats[:, cv2.CC_STAT_AREA] < 0.0004 * shadow.size
        small[0] = False
        rounded[small[labels]] = not wanted
    return rounded


def _smooth(picture: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(picture, (0, 0), 1.5).astype(np.float32) + 1


def _cast_by(possible: np.ndarray, clearly_dark: np.ndarray, people: np.ndarray) -> np.ndarray:
    """Keep dark areas that lie at someone's feet, or just below them in a jump."""
    if not people.any():
        return np.zeros_like(possible)
    reach = np.zeros_like(people)
    count, bodies, sizes, _ = cv2.connectedComponentsWithStats(people.astype(np.uint8))
    for body in range(1, count):
        height = sizes[body, cv2.CC_STAT_HEIGHT]
        feet = bodies == body
        feet[: sizes[body, cv2.CC_STAT_TOP] + 3 * height // 4] = False
        reach |= _grow(feet, max(3, height // 12))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(possible.astype(np.uint8))
    keep = np.zeros(len(stats), bool)
    keep[np.unique(labels[reach & possible])] = True
    keep &= np.bincount(labels[clearly_dark], minlength=len(stats)) > 0.1 * stats[:, cv2.CC_STAT_AREA]
    keep &= stats[:, cv2.CC_STAT_AREA] > 0.0004 * people.size
    keep[0] = False
    return keep[labels]


def _grow(area: np.ndarray, radius: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(area.astype(np.uint8), kernel) > 0
