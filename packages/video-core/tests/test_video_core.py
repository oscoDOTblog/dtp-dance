import shutil
from fractions import Fraction

import cv2
import numpy as np
import pytest
from video_core.masks import MaskStore, find_people, key_frames
from video_core.shots import find_shots
from video_core.track import find_dancers, frames_with_masks, main_dancers
from video_core.video import Writer, open_clip, read_frames

W, H = 320, 180


def picture(*boxes, background=60):
    """Bright squares ("people") on a dark background: (x, y, size) each."""
    image = np.full((H, W, 3), background, np.uint8)
    for x, y, size in boxes:
        image[y : y + size, x : x + size] = 230
    return image


def bright_squares(image):
    """A stand-in for the model: every bright area is a person, biggest first."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((image[..., 0] > 180).astype(np.uint8))
    order = sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [labels == i for i in order]


@pytest.fixture
def make_clip(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")

    def make(images):
        path = tmp_path / "source.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
        for image in images:
            writer.write(image[..., ::-1])
        writer.release()
        return open_clip(path)

    return make


def test_fast_movement_is_not_a_cut_but_a_new_scene_is():
    moving = [picture((i * 20, 40, 80)) for i in range(10)]
    other = [picture((200, 40, 80), background=140) for _ in range(5)]
    assert find_shots(moving + other) == [range(0, 10), range(10, 15)]


def test_no_frames_means_no_shots():
    assert find_shots([]) == []


def test_key_frames_include_both_ends_of_each_shot():
    assert key_frames([range(0, 6), range(6, 7)], every=2) == [[0, 2, 4, 5], [6]]


def test_dancers_keep_their_number_when_their_order_flips(make_clip, tmp_path):
    # The second square grows bigger than the first, so the model lists them the other way round.
    images = [picture((20 + 4 * i, 40, 50), (220 - 4 * i, 40, 40 + 2 * i)) for i in range(10)]
    clip = make_clip(images)
    store, keys = MaskStore(clip, {}, tmp_path / "masks"), [list(range(10))]
    find_people(clip, store, keys[0], lambda: bright_squares)
    dancers = find_dancers(store, keys)
    assert len(dancers) == 2
    assert all(len(d.labels) == 10 for d in dancers)
    assert all(len(set(d.labels.values())) == 2 for d in dancers)


def test_small_people_are_left_out_by_default(make_clip, tmp_path):
    clip = make_clip([picture((40, 40, 90), (250, 20, 20))] * 3)
    store, keys = MaskStore(clip, {}, tmp_path / "masks"), [[0, 1, 2]]
    find_people(clip, store, keys[0], lambda: bright_squares)
    dancers = find_dancers(store, keys)
    assert len(dancers) == 2
    assert main_dancers(dancers) == [0]


def test_saved_frames_are_not_run_again(make_clip, tmp_path):
    clip = make_clip([picture((40, 40, 60))] * 4)
    store = MaskStore(clip, {}, tmp_path / "masks")
    assert find_people(clip, store, [0, 2], lambda: bright_squares) == 2
    assert find_people(clip, store, [0, 1, 2, 3], lambda: bright_squares) == 2
    assert find_people(clip, store, [0, 1, 2, 3], lambda: pytest.fail("loaded the model")) == 0


def test_skipped_frames_get_a_mask_that_follows_the_person(make_clip, tmp_path):
    images = [picture((100 + 3 * i, 50, 70)) for i in range(5)]
    clip = make_clip(images)
    store, keys = MaskStore(clip, {}, tmp_path / "masks"), [[0, 2, 4]]
    find_people(clip, store, keys[0], lambda: bright_squares)
    frames = list(frames_with_masks(read_frames(clip), keys, store, find_dancers(store, keys)))
    assert len(frames) == 5
    for i, (shot, _, masks) in enumerate(frames):
        truth = images[i][..., 0] > 180
        found = masks[0] > 0.5
        assert shot == 0
        assert (truth & found).sum() / (truth | found).sum() > 0.93


def test_written_colors_and_length_survive(make_clip, tmp_path):
    clip = make_clip([picture((40, 40, 60))] * 6)
    output = tmp_path / "out.mp4"
    with Writer(output, clip) as writer:
        for frame in read_frames(clip):
            flat = np.empty_like(frame)
            flat[:] = (232, 62, 176)
            writer.write(flat)
    result = open_clip(output)
    frames = list(read_frames(result))
    assert result.fps == Fraction(30)
    assert len(frames) == 6
    assert np.abs(frames[3].astype(int) - (232, 62, 176)).max() <= 4


def test_filled_in_masks_are_never_see_through(make_clip, tmp_path):
    # Moves far enough between key frames that the masks on either side disagree.
    clip = make_clip([picture((30 + 25 * i, 50, 30)) for i in range(7)])
    store, keys = MaskStore(clip, {}, tmp_path / "masks"), [[0, 2, 4, 6]]
    find_people(clip, store, keys[0], lambda: bright_squares)
    for _, _, masks in frames_with_masks(read_frames(clip), keys, store, find_dancers(store, keys)):
        for mask in masks.values():
            unsure = ((mask > 0.2) & (mask < 0.8)).astype(np.uint8)
            assert cv2.erode(unsure, np.ones((5, 5), np.uint8)).sum() == 0
