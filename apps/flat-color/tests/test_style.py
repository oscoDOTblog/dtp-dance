import argparse

import numpy as np
import pytest
from flat_color.cli import _palette
from flat_color.style import Look, auto_black, draw

LOOK = Look(background=(232, 62, 176), dancer=(116, 48, 168), black_below=80)


def scene():
    """A dancer with a light top half and dark bottom half, on a busy background."""
    image = np.random.default_rng(0).integers(0, 255, (1080, 1080, 3), np.uint8)
    image[300:600, 400:700] = 200
    image[600:900, 400:700] = 20
    mask = np.zeros((1080, 1080), np.float32)
    mask[300:900, 400:700] = 1
    return image, mask


def test_background_top_and_bottom_get_their_flat_colors():
    image, mask = scene()
    result = draw(image, [mask], LOOK)
    assert (result[:250] == LOOK.background).all()
    assert (result[350:550, 450:650] == LOOK.dancer).all()
    assert (result[650:850, 450:650] == 0).all()


def test_no_dancers_leaves_only_background():
    image, _ = scene()
    assert (draw(image, [], LOOK) == LOOK.background).all()


def test_shadow_is_black_and_behind_the_dancer():
    image, mask = scene()
    shadow = np.zeros_like(mask)
    shadow[400:1000, 500:900] = 1
    result = draw(image, [mask], LOOK, shadow)
    assert (result[450:950, 750:850] == 0).all()
    assert (result[420:550, 520:650] == LOOK.dancer).all()


def test_auto_black_keeps_gray_clothes_out_of_the_dark_group():
    dark, gray, white = np.full(500, 25), np.full(500, 95), np.full(200, 230)
    assert 25 < auto_black(np.concatenate([dark, gray, white]).astype(np.uint8)) <= 95


def test_auto_black_copes_with_one_brightness_and_with_nothing():
    auto_black(np.full(100, 90, np.uint8))
    assert auto_black(np.zeros(0, np.uint8)) == 0


def test_palette_text():
    assert _palette("ff0000:#00ff00") == [((255, 0, 0), (0, 255, 0))]
    for bad in ("ff0000", "ff0000:zzzzzz", "a:b:c"):
        with pytest.raises(argparse.ArgumentTypeError):
            _palette(bad)
