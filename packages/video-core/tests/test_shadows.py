import cv2
import numpy as np
import pytest
from video_core.shadows import ShadowFinder

W, H = 480, 640


class Scene:
    """Someone standing in place with a swaying shadow, on a slightly grainy floor.

    Stands in for a MaskStore, and knows the right answer.
    """

    def __init__(self, shadow=0.5, wobble=0.0, drift="none", frames=30):
        self.shadow, self.wobble, self.drift, self.frames = shadow, wobble, drift, range(frames)
        grain = np.random.default_rng(0).normal(0, 1, (H, W)).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 2)
        self.floor = np.float32([160, 150, 135]) + 5 * (grain / grain.std())[..., None]
        for x in range(20, W, 60):
            cv2.line(self.floor, (x, 0), (x, H), (120, 112, 100), 2)

    def _shift(self, picture, frame):
        move = np.float32([[1, 0, self.wobble * np.sin(frame / 4)], [0, 1, self.wobble * np.cos(frame / 5)]])
        return cv2.warpAffine(picture, move, (W, H), borderMode=cv2.BORDER_REPLICATE)

    def labels(self, frame):
        person = np.zeros((H, W), np.uint8)
        cv2.rectangle(person, (200, 150), (260, 450), 1, -1)
        return self._shift(person, frame)

    def true_shadow(self, frame):
        area = np.zeros((H, W), np.uint8)
        # The tip sways but the part by the feet is always dark.
        cv2.line(area, (230, 445), (380, 520 + round(35 * np.sin(frame / 3))), 1, 50)
        return self._shift(area, frame) * (self.labels(frame) == 0) > 0

    def thumbnail(self, frame):
        picture = self._shift(self.floor, frame)
        picture[self.true_shadow(frame)] *= 1 - self.shadow
        picture[self.labels(frame) > 0] = (60, 80, 150)
        return self._drift(picture, frame / len(self.frames)).clip(0, 255).astype(np.uint8)

    def _drift(self, picture, time):
        """What a phone does while filming: shift color or exposure, or light one side more."""
        if self.drift == "color":
            return picture * np.float32([1 + 0.16 * time, 1, 1 - 0.16 * time])
        if self.drift == "exposure":
            return picture * (1 - 0.25 * time)
        if self.drift == "uneven":
            return picture * (1 + 0.18 * time * np.linspace(-1, 1, W, dtype=np.float32)[None, :, None])
        return picture


def overlaps(scene, finder):
    """Play the clip in order. Returns how well the drawn shadow matches the true one, per frame."""
    result = []
    for frame in scene.frames:
        person = scene.labels(frame) > 0
        found = (finder(scene.thumbnail(frame), [person.astype(np.float32)]) > 0.5) & ~person
        truth = scene.true_shadow(frame)
        result.append((truth & found).sum() / max(1, (truth | found).sum()))
    return result


@pytest.mark.parametrize(
    ("wobble", "drift"), [(0, "none"), (5, "none"), (5, "color"), (5, "exposure"), (5, "uneven")]
)
def test_finds_the_shadow_of_someone_who_stays_in_place(wobble, drift):
    scene = Scene(wobble=wobble, drift=drift)
    assert min(overlaps(scene, ShadowFinder(scene, list(scene.frames)))) > 0.7


def test_no_shadow_means_nothing_is_drawn():
    scene = Scene(shadow=0)
    finder = ShadowFinder(scene, list(scene.frames))
    assert not finder.has_shadows
    person = (scene.labels(10) > 0).astype(np.float32)
    assert not finder(scene.thumbnail(10), [person]).any()


def test_a_camera_that_travels_is_reported():
    scene = Scene(wobble=200)
    finder = ShadowFinder(scene, list(scene.frames))
    assert finder.camera_moves
    assert not finder.has_shadows


def test_one_frame_shot_does_not_crash():
    scene = Scene()
    assert not ShadowFinder(scene, [0]).has_shadows
