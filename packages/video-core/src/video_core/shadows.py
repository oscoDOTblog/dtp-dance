"""Find the shadows dancers cast, by comparing each frame with the empty floor.

A shadow makes the floor darker without changing its color. To know how bright the
empty floor is, we look at the same spot in many frames and take one of its brightest
moments. That needs no model, only a camera that stays roughly in place. Small
hand-held movement is lined up first.

Someone who dances in place keeps part of the floor dark the whole time. So we start
from the parts that do change, learn what the floor looks like there with and without
the shadow, and use that to find the parts that never change.

Phones keep adjusting color and exposure while they film, so every frame is matched to
the reference first, area by area. Otherwise a small change looks like a shadow.
"""

from typing import NamedTuple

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


class Levels(NamedTuple):
    """Brightness limits for a shot, as a share of the empty floor's. Fixed, so nothing pops in and out."""

    slightly: float = 1 - SLIGHTLY_DARKER
    clearly: float = 1 - CLEARLY_DARKER
    edge: float = 1.0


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
            shared = seen & ~self._reference_people
            matched = _match_light(picture, self._reference, shared, body | self._reference_people)
            pictures.append(np.rint(matched).clip(0, 255).astype(np.uint8))
            visible.append(seen)
            people.append(body)
        self.camera_moves = len(pictures) < 0.7 * len(frames)
        self._last_move = STILL
        self._floor, self._known = _brightest(np.stack(pictures), np.stack(visible))
        self._levels = Levels()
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

        light, same_color = _light(small, floor, known & ~near, everyone)
        shadow = _shadow(light, same_color & known & ~near, everyone, self._levels)
        # Close the thin gap left around the feet.
        shadow |= _grow(shadow, 5) & near
        shadow = _tidy(shadow)
        soft = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 1.2)
        return cv2.resize(soft, image.shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def _brighten_always_dark(self, pictures: list, visible: list, people: list) -> None:
        """Settle on one set of levels for the shot, then find floor that is in shadow most
        of the time and fill in how it looks without."""
        views = [_light(p, self._floor, seen, body) for p, seen, body in zip(pictures, visible, people)]
        spread = [float(np.median(np.abs(light[seen] - 1))) for (light, _), seen in zip(views, visible) if seen.any()]
        noise = 1.48 * float(np.median(spread)) if spread else 0.0
        self._levels = Levels(1 - max(SLIGHTLY_DARKER, 3 * noise), 1 - max(CLEARLY_DARKER, 5 * noise))

        shadows = [
            _shadow(light, same & seen, body, self._levels)
            for (light, same), seen, body in zip(views, visible, people)
        ]
        found = [s.any() for s in shadows]
        self.has_shadows = not self.camera_moves and sum(found) >= MIN_PRESENCE * len(pictures)
        if not any(found):
            return
        times_dark = np.zeros(self._known.shape, np.float32)
        for picture, seen, certain in zip(pictures, visible, shadows):
            times_dark += _spread(certain, picture, self._floor, seen)
        share = times_dark / np.maximum(np.sum(visible, axis=0), 1)
        dark = _grow(share > ALWAYS_DARK, 3)
        fill = dark | ~self._known
        self._floor = cv2.inpaint(self._floor, fill.astype(np.uint8), 5, cv2.INPAINT_TELEA)

        # Shadows fade at the edge. Draw the line halfway between lit floor and full shadow.
        depths = []
        for picture, seen, body in list(zip(pictures, visible, people))[::4]:
            light, same = _light(picture, self._floor, seen, body)
            deep = _shadow(light, same & seen, body, self._levels) & (light < self._levels.clearly)
            if deep.any():
                depths.append(float(np.median(light[deep])))
        if depths:
            self._levels = self._levels._replace(edge=(1 + float(np.median(depths))) / 2)

    def _people(self, labels: np.ndarray) -> np.ndarray:
        size = self._reference.shape[1::-1]
        return _grow(cv2.resize((labels > 0).astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0, 3)

    def _line_up(self, picture: np.ndarray, people: np.ndarray) -> np.ndarray | None:
        """How to move this picture onto the reference. None if the camera went somewhere else."""
        a, b = (_texture(p) for p in (picture, self._reference))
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


def _brightest(pictures: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each spot, a bright moment among the pictures where no person covers it."""
    count = visible.sum(0)
    values = np.sort(np.where(visible[..., None], pictures, 0), axis=0)
    index = len(pictures) - count + np.floor(BRIGHT_MOMENT * np.maximum(count - 1, 0)).astype(int)
    index = np.minimum(index, len(pictures) - 1)
    return np.take_along_axis(values, np.broadcast_to(index[None, ..., None], (1, *index.shape, 3)), 0)[0], count > 0


def _texture(picture: np.ndarray) -> np.ndarray:
    """Gray picture with even brightness and contrast, so only its details are compared."""
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 12)
    contrast = np.sqrt(cv2.GaussianBlur(detail**2, (0, 0), 12)) + 4
    return (128 + 40 * detail / contrast).clip(0, 255).astype(np.uint8)


def _match_light(picture: np.ndarray, target: np.ndarray, usable: np.ndarray, people: np.ndarray) -> np.ndarray:
    """Give a picture the target's color and brightness, area by area."""
    # Light changes slowly across a picture, so a small copy is enough to measure it.
    size = (picture.shape[1] // 4, picture.shape[0] // 4)
    now, wanted = (cv2.resize(p, size, interpolation=cv2.INTER_AREA).astype(np.float32) + 1 for p in (picture, target))
    usable, people = (cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for m in (usable, people))
    ratio = wanted / now
    usable &= (now.min(2) > 12) & (now.max(2) < 245)
    if usable.sum() < 0.02 * usable.size:
        return picture.astype(np.float32)
    # The floor around the feet may be in shadow, which must not be evened out.
    away = usable & ~_around_feet(people)
    if away.sum() > 0.05 * usable.size:
        usable = away
    gain = np.median(ratio[usable], axis=0)
    wide = min(size) / 6
    for _ in range(2):
        off = np.abs(ratio / gain - 1).max(2)
        weight = (usable & (off < 0.25)).astype(np.float32)
        reach = cv2.GaussianBlur(weight, (0, 0), wide)
        # Far from anything usable, fall back on the average.
        average = (ratio * weight[..., None]).sum((0, 1)) / max(1.0, float(weight.sum()))
        total = cv2.GaussianBlur(ratio * weight[..., None], (0, 0), wide)
        gain = (total + 0.02 * average) / (reach[..., None] + 0.02)
    gain = cv2.resize(gain.astype(np.float32), picture.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return (picture.astype(np.float32) + 1) * gain - 1


def _around_feet(people: np.ndarray) -> np.ndarray:
    """The lower part of each person and a wide margin around it."""
    area = np.zeros(people.shape, np.uint8)
    count, _, sizes, _ = cv2.connectedComponentsWithStats(people.astype(np.uint8))
    for x, y, w, h, _ in sizes[1:count]:
        cv2.ellipse(area, (int(x + w // 2), int(y + h)), (int(0.6 * h), int(0.35 * h)), 0, 0, 360, 1, -1)
    return area > 0


def _light(
    picture: np.ndarray, floor: np.ndarray, open_floor: np.ndarray, people: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How bright each spot is compared with the empty floor, and whether it kept its color."""
    now, usual = _smooth(_match_light(picture, floor, open_floor, people)), _smooth(floor)
    color_change = np.abs(now / now.sum(2, keepdims=True) - usual / usual.sum(2, keepdims=True)).max(2)
    return now.sum(2) / usual.sum(2), color_change < MAX_COLOR_CHANGE


def _shadow(light: np.ndarray, allowed: np.ndarray, people: np.ndarray, levels: Levels) -> np.ndarray:
    """Floor near someone's feet that is darker than usual."""
    possible = (allowed & (light < levels.slightly)).astype(np.uint8)
    possible = cv2.morphologyEx(possible, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return _cast_by(possible, light < levels.clearly, people) & (light < levels.edge)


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
    return cv2.GaussianBlur(picture, (0, 0), 1.5).astype(np.float32).clip(0, None) + 1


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
