"""Follow each person from frame to frame, and fill in the frames the model skipped."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from .masks import MaskStore

MIN_OVERLAP = 0.2
MAX_MISSED = 15  # key frames a person can vanish for and still be the same person


@dataclass
class Dancer:
    shot: int
    # Frame number -> this person's label number in the saved result.
    labels: dict[int, int] = field(default_factory=dict)
    areas: list[float] = field(default_factory=list)
    box: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def size(self) -> float:
        """Typical share of the frame this person covers."""
        return float(np.median(self.areas))


def find_dancers(store: MaskStore, keys: list[list[int]]) -> list[Dancer]:
    """Link people across key frames. A camera cut always starts new dancers.

    Sorted by shot, then most prominent first.
    """
    result = []
    for shot, frames in enumerate(keys):
        dancers: list[Dancer] = []
        for position, frame in enumerate(frames):
            labels = store.labels(frame)
            boxes = _boxes(labels)
            recent = set(frames[max(0, position - MAX_MISSED) : position])
            open_dancers = [d for d in dancers if recent & d.labels.keys()]
            pairs = sorted(
                ((_overlap(d.box, box), i, label)
                 for i, d in enumerate(open_dancers) for label, box in boxes.items()),
                reverse=True,
            )  # fmt: skip
            matched: dict[int, Dancer] = {}
            used = set()
            for overlap, i, label in pairs:
                if overlap >= MIN_OVERLAP and i not in used and label not in matched:
                    matched[label] = open_dancers[i]
                    used.add(i)
            for label, box in boxes.items():
                if label not in matched:
                    matched[label] = Dancer(shot)
                    dancers.append(matched[label])
                dancer = matched[label]
                dancer.labels[frame] = label
                dancer.areas.append(float((labels == label).mean()))
                dancer.box = box
        result += sorted(dancers, key=lambda d: -d.size * len(d.labels))
    return result


def main_dancers(dancers: list[Dancer]) -> list[int]:
    """Everyone at least a third as big as the biggest person in the same shot."""
    biggest: dict[int, float] = {}
    for d in dancers:
        biggest[d.shot] = max(biggest.get(d.shot, 0.0), d.size)
    return [i for i, d in enumerate(dancers) if d.size >= biggest[d.shot] / 3]


def _boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    boxes = {}
    for label in range(1, int(labels.max()) + 1):
        x, y, w, h = cv2.boundingRect((labels == label).astype(np.uint8))
        if w:
            boxes[label] = (x, y, x + w, y + h)
    return boxes


def _overlap(a: tuple, b: tuple) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def frames_with_masks(
    frames: Iterator[np.ndarray],
    keys: list[list[int]],
    store: MaskStore,
    dancers: list[Dancer],
) -> Iterator[tuple[int, np.ndarray, dict[int, np.ndarray]]]:
    """Yield (shot, frame, masks) for every frame.

    Masks are float32, from 0 to 1, under each dancer's place in the list.
    """
    for shot, shot_keys in enumerate(keys):
        places = [i for i, d in enumerate(dancers) if d.shot == shot]
        cast = [dancers[i] for i in places]

        def masks_at(frame: int) -> list[np.ndarray | None]:
            labels = store.labels(frame)
            return [(labels == d.labels[frame]).astype(np.float32) if frame in d.labels else None for d in cast]

        image = next(frames, None)
        if image is None:
            return
        masks = masks_at(shot_keys[0])
        yield shot, image, {i: m for i, m in zip(places, masks) if m is not None}

        for a, b in zip(shot_keys, shot_keys[1:]):
            images = [image, *(f for _, f in zip(range(b - a), frames))]
            if len(images) <= b - a:
                return
            next_masks = masks_at(b)
            for step in range(1, b - a):
                between = [
                    _between(images[0], images[step], images[-1], m, n, step / (b - a))
                    for m, n in zip(masks, next_masks)
                ]
                yield shot, images[step], {i: m for i, m in zip(places, between) if m is not None}
            image, masks = images[-1], next_masks
            yield shot, image, {i: m for i, m in zip(places, masks) if m is not None}


def masks_at(
    frame: int,
    image_at: Callable[[int], np.ndarray],
    keys: list[list[int]],
    store: MaskStore,
    dancers: list[Dancer],
) -> dict[int, np.ndarray]:
    """The masks for one frame anywhere in the clip, at the size of the images given."""
    shot = next(i for i, frames in enumerate(keys) if frames[0] <= frame <= frames[-1])
    before = max(k for k in keys[shot] if k <= frame)
    after = min(k for k in keys[shot] if k >= frame)
    size = image_at(frame).shape[1::-1]

    def at(key: int, labels: np.ndarray, dancer: Dancer) -> np.ndarray | None:
        if key not in dancer.labels:
            return None
        return cv2.resize((labels == dancer.labels[key]).astype(np.float32), size, interpolation=cv2.INTER_AREA)

    first = store.labels(before)
    second = first if after == before else store.labels(after)
    result = {}
    for i, dancer in enumerate(dancers):
        if dancer.shot != shot:
            continue
        mask = at(before, first, dancer)
        if after != before:
            t = (frame - before) / (after - before)
            mask = _between(image_at(before), image_at(frame), image_at(after), mask, at(after, second, dancer), t)
        if mask is not None and mask.max() > 0.5:
            result[i] = mask
    return result


def _between(before, now, after, mask_before, mask_after, t) -> np.ndarray | None:
    """Move the masks on either side to where the person is now, and combine them."""
    if mask_before is None or mask_after is None:
        # Seen on one side only: switch halfway.
        near, image = (mask_before, before) if t <= 0.5 else (mask_after, after)
        return None if near is None else _move(near, image, now)[0]
    first, first_error = _move(mask_before, before, now)
    second, second_error = _move(mask_after, after, now)
    # Where they disagree, trust the side whose picture looks more like this frame, then
    # settle on in or out. A plain average leaves see-through hands and feet.
    a, b = (1 - t) / first_error**2, t / second_error**2
    mixed = cv2.GaussianBlur((a * first + b * second) / (a + b), (0, 0), 1.5)
    return ((mixed - 0.5) * 4 + 0.5).clip(0, 1)


def _move(mask: np.ndarray, source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move a mask along with the picture. Also returns how far off the moved picture is, per pixel."""
    height, width = mask.shape
    scale = min(1.0, 640 / max(height, width))
    small = (round(width * scale), round(height * scale))
    a, b = (cv2.resize(i, small, interpolation=cv2.INTER_AREA) for i in (target, source))
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(
        cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), None
    )
    moved = cv2.remap(b, *_places(flow), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    error = cv2.GaussianBlur(cv2.absdiff(moved, a).astype(np.float32).sum(2), (0, 0), 2.5) + 3
    flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) / scale
    return (
        cv2.remap(mask, *_places(flow), cv2.INTER_LINEAR),
        cv2.resize(error, (width, height), interpolation=cv2.INTER_LINEAR),
    )


def _places(flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = flow.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return x + flow[..., 0], y + flow[..., 1]
