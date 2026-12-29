"""The look: one flat background, one flat dancer color, black shapes and thin lines."""

from dataclasses import dataclass

import cv2
import numpy as np

Color = tuple[int, int, int]

# (background, dancer), used in turn as the shot changes.
PALETTE: list[tuple[Color, Color]] = [
    ((232, 62, 176), (116, 48, 168)),
    ((48, 112, 240), (146, 212, 246)),
    ((72, 160, 78), (238, 224, 72)),
    ((240, 176, 60), (36, 88, 200)),
    ((238, 224, 72), (124, 50, 176)),
]


# Haze removal: how far to look for something dark and how gradual haze is, as a share of
# the person's height, and the most to take out (0-255).
HAZE_REACH = 0.07
HAZE_SMOOTHNESS = 0.045
MAX_HAZE = 60

DARK_PEAK = 60  # hair and dark clothes sit below this brightness


@dataclass(frozen=True)
class Look:
    background: Color
    dancer: Color
    black_below: float  # brightness, 0-255
    lines: float = 1.0  # line thickness; 0 turns lines off


def auto_black(brightness: np.ndarray) -> float:
    """Pick the brightness below which a dancer is painted black."""
    if brightness.size == 0:
        return 0.0
    count = np.bincount(brightness.ravel(), minlength=256).astype(np.float64)
    cutoff = _end_of_dark_tones(count)
    return float(np.clip(_darkest_of_three(count) if cutoff is None else cutoff, 25, 130))


def _end_of_dark_tones(count: np.ndarray) -> int | None:
    """Hair and dark clothes make a peak at the dark end. Find where it runs out.

    None if this dancer has no such peak.
    """
    smooth = cv2.GaussianBlur(count[None], (0, 0), 4, borderType=cv2.BORDER_CONSTANT).ravel()
    rising = np.diff(smooth) > 0
    tops = [i for i in range(1, DARK_PEAK) if rising[i - 1] and not rising[i] and smooth[i] > 0.4 * smooth.max()]
    if not tops:
        return None
    for i in range(tops[-1], 255):
        if rising[i] or smooth[i] < 0.25 * smooth[tops[-1]]:
            return i
    return None


def _darkest_of_three(count: np.ndarray) -> int:
    """Split the tones into dark, middle and light (Otsu), and return the top of the dark group.

    Two groups are not enough: white shoes would push grey clothes and skin into the dark one.
    """
    below = np.concatenate([[0.0], np.cumsum(count)])
    total = np.concatenate([[0.0], np.cumsum(count * np.arange(256))])

    def spread(start, end):  # Otsu's score for the group start <= brightness < end
        size = below[end] - below[start]
        return np.divide((total[end] - total[start]) ** 2, size, out=np.zeros_like(size), where=size > 0)

    low, high = np.triu_indices(257, k=1)
    score = spread(np.zeros_like(low), low) + spread(low, high) + spread(high, np.full_like(high, 256))
    return int(low[np.argmax(score)])


def clear_haze(gray: np.ndarray, person: np.ndarray) -> np.ndarray:
    """Take out the pale veil that a bright window or lamp lays over part of a person.

    Haze lifts everything under it, the darkest things too. So look for how dark each
    neighborhood of the person gets, and lower the parts where even that is pale.
    """
    height = int(np.ptp(np.nonzero(person.any(1))[0])) + 1 if person.any() else 0
    step = max(1, height // 150)
    size = (max(1, gray.shape[1] // step), max(1, gray.shape[0] // step))
    inside = cv2.resize(person.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.9
    if inside.sum() < 50:
        return gray.astype(np.float32)
    small = cv2.resize(cv2.GaussianBlur(gray, (0, 0), step / 3 + 0.3), size, interpolation=cv2.INTER_AREA)
    tall = height / step
    reach = 2 * round(HAZE_REACH * tall) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))
    darkest = cv2.erode(np.where(inside, small, 255).astype(np.float32), kernel)
    # Haze changes gradually, so smooth it, counting only spots on the person.
    spread = HAZE_SMOOTHNESS * tall
    darkest = cv2.GaussianBlur(np.where(inside, darkest, 0).astype(np.float32), (0, 0), spread)
    darkest /= cv2.GaussianBlur(inside.astype(np.float32), (0, 0), spread) + 1e-3
    # Limited, so that white clothes are not mistaken for haze and turned black.
    haze = (darkest - np.percentile(darkest[inside], 10)).clip(0, MAX_HAZE)
    haze = cv2.resize(haze, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return (gray.astype(np.float32) - haze).clip(0, 255)


def draw(image: np.ndarray, masks: list[np.ndarray], look: Look, shadow: np.ndarray | None = None) -> np.ndarray:
    """Draw every dancer over the flat background. Masks and shadow go from 0 to 1."""
    canvas = np.empty_like(image)
    canvas[:] = look.background
    # Sizes below are written for 1080p.
    unit = min(image.shape[:2]) / 1080
    if shadow is not None and shadow.any():
        light = 1 - _soft_step(shadow, 0.35, 0.65)
        canvas = np.rint(canvas * light[..., None]).astype(np.uint8)
    for mask in masks:
        x, y, w, h = cv2.boundingRect((mask > 0.1).astype(np.uint8))
        if not w:
            continue
        pad = round(24 * unit) + 4
        area = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        canvas[area] = _draw_one(canvas[area], image[area], mask[area], look, unit)
    return canvas


def _draw_one(canvas: np.ndarray, image: np.ndarray, mask: np.ndarray, look: Look, unit: float) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    smooth = cv2.bilateralFilter(gray, 7, 30, 5 * unit + 1).astype(np.float32)

    shape = _snap_to_edges(mask, gray, round(6 * unit) + 1)
    shape = _soft_step(cv2.GaussianBlur(shape, (0, 0), 1.6 * unit + 0.4), 0.35, 0.65)

    smooth = clear_haze(smooth, mask > 0.5)
    dark = _drop_specks((smooth < look.black_below) & (shape > 0.5), round(250 * unit**2))
    ink = _soft_step(cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 1.6 * unit + 0.4), 0.35, 0.65)
    if look.lines > 0:
        # Light lines inside black areas, so arms and folds still read.
        ink *= 1 - _lines(255 - smooth, (ink * shape), look.lines * unit)
        ink = np.maximum(ink, _lines(smooth, shape, look.lines * unit))
        ink = np.maximum(ink, _outline(shape, look.lines * unit))

    dancer = np.float32(look.dancer) * (1 - ink[..., None])
    mixed = canvas * (1 - shape[..., None]) + dancer * shape[..., None]
    return np.rint(mixed).clip(0, 255).astype(np.uint8)


def _snap_to_edges(mask: np.ndarray, gray: np.ndarray, radius: int) -> np.ndarray:
    """Guided filter: pull the mask's edge onto the nearest edge in the picture."""
    size = (2 * radius + 1, 2 * radius + 1)
    guide = gray.astype(np.float32) / 255
    mean_guide, mean_mask = cv2.blur(guide, size), cv2.blur(mask, size)
    covariance = cv2.blur(guide * mask, size) - mean_guide * mean_mask
    variance = cv2.blur(guide * guide, size) - mean_guide**2
    a = covariance / (variance + 1e-3)
    b = mean_mask - a * mean_guide
    return (cv2.blur(a, size) * guide + cv2.blur(b, size)).clip(0, 1)


def _lines(smooth: np.ndarray, shape: np.ndarray, thickness: float) -> np.ndarray:
    """Thin dark lines where brightness changes: folds, fingers, faces."""
    sigma = 1.0 * thickness + 0.5
    # Darker than its surroundings -> positive.
    difference = cv2.GaussianBlur(smooth, (0, 0), sigma * 1.8) - cv2.GaussianBlur(smooth, (0, 0), sigma)
    strength = _soft_step(difference, 2.0, 5.0)
    long_enough = _drop_specks(strength > 0.3, round(40 * thickness + 10), fill_holes=False)
    inside = cv2.erode((shape > 0.9).astype(np.uint8), np.ones((3, 3), np.uint8))
    return strength * cv2.dilate(long_enough.astype(np.uint8), np.ones((3, 3), np.uint8)) * inside


def _outline(shape: np.ndarray, thickness: float) -> np.ndarray:
    size = max(3, 2 * round(2 * thickness) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # Treat the edge of the frame as inside, so no line runs along it.
    inner = cv2.erode(shape, kernel, borderType=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(1 - inner, (0, 0), 0.6)


def _drop_specks(area: np.ndarray, smallest: int, fill_holes: bool = True) -> np.ndarray:
    """Remove tiny islands, which would otherwise flicker."""
    result = _keep_large(area, smallest)
    return ~_keep_large(~result, smallest) if fill_holes else result


def _keep_large(area: np.ndarray, smallest: int) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(area.astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= smallest
    keep[0] = False
    return keep[labels]


def _soft_step(value: np.ndarray, low: float, high: float) -> np.ndarray:
    t = ((value - low) / (high - low)).clip(0, 1)
    return t * t * (3 - 2 * t)
