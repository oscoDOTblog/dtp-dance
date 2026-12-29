import numpy as np
import pytest
from flat_color.cast import CastShadow
from video_core.track import Dancer


class Store:
    """One person per frame, as a plain box: (left, top, right, bottom)."""

    def __init__(self, *boxes, size=(600, 400)):
        self.boxes, self.size = boxes, size

    def labels(self, frame):
        result = np.zeros(self.size, np.uint8)
        left, top, right, bottom = self.boxes[frame]
        result[top:bottom, left:right] = 1
        return result


def cast(store, frame=0):
    dancer = Dancer(0, labels={i: 1 for i in range(len(store.boxes))})
    mask = (store.labels(frame) == 1).astype(np.float32)
    return mask > 0.5, CastShadow(store, dancer, fps=30)(mask, frame) > 0.5


@pytest.mark.parametrize(
    ("box", "side", "down"),
    [((60, 100, 100, 400), 1, 1), ((300, 100, 340, 400), -1, 1), ((60, 290, 100, 590), 1, -1)],
)
def test_shadow_touches_the_feet_and_falls_where_there_is_room(box, side, down):
    person, shadow = cast(Store(box))
    assert (person & shadow).any()
    ys, xs = np.nonzero(shadow & ~person)
    assert np.sign(xs.mean() - (box[0] + box[2]) / 2) == side
    assert np.sign(ys.mean() - box[3]) == down


def test_shadow_follows_the_dancer_down_the_frame():
    store = Store(*[(60, 100 + 5 * i, 100, 400 + 5 * i) for i in range(20)])
    for frame in (0, 10, 19):
        person, shadow = cast(store, frame)
        assert (person & shadow).any()
