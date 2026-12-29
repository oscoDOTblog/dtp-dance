import argparse

import numpy as np
import pytest
from flat_color.cli import _palette
from flat_color.style import Look, auto_black, clear_haze, draw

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


def hazy_person(haze):
    """Someone in dark clothes with a light face, and haze over the upper half."""
    gray = np.full((600, 300), 200, np.float32)
    person = np.zeros((600, 300), bool)
    person[50:550, 100:200] = True
    gray[person] = 40
    gray[90:120, 130:170] = 120
    gray[:, :] += haze * np.clip((330 - np.arange(600)) / 60, 0, 1)[:, None]
    return gray, person


def test_haze_no_longer_splits_dark_clothes_in_two():
    gray, person = hazy_person(haze=45)
    clear = clear_haze(gray, person)
    assert abs(clear[200:260, 120:180].mean() - clear[450:500, 120:180].mean()) < 12
    assert clear[100:110, 140:160].mean() > clear[200:260, 120:180].mean() + 50


def test_a_clear_picture_is_left_alone():
    gray, person = hazy_person(haze=0)
    assert np.abs(clear_haze(gray, person) - gray)[person].max() < 3


def test_all_white_clothes_are_not_turned_black():
    gray, person = hazy_person(haze=0)
    gray[50:300, 100:200] = 220
    assert clear_haze(gray, person)[80:250, 120:180].min() > 130


def test_auto_black_stops_where_the_dark_tones_run_out():
    rng = np.random.default_rng(0)
    clothes, skin = rng.normal(40, 7, 9000), rng.normal(110, 15, 2000)
    cutoff = auto_black(np.concatenate([clothes, skin]).clip(0, 255).astype(np.uint8))
    assert 50 < cutoff < 75
