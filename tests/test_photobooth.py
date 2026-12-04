import numpy as np
import pytest

from photobooth import (
    BORDER, FRAME_WIDTH, GAP, add_grain, boost_contrast, booth_frame, make_strip, to_gray, vignette_mask,
)


def _photo(h=200, w=160, color=(40, 120, 220)):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    img[h // 4:h // 2, w // 4:w // 2] = 255
    return img


def test_gray_uses_luminance_weights():
    pixel = np.array([[[255, 0, 0]]], np.uint8)
    assert to_gray(pixel)[0, 0] == 29
    pixel = np.array([[[0, 255, 0]]], np.uint8)
    assert to_gray(pixel)[0, 0] == 150


def test_vignette_is_brightest_in_the_centre_and_darker_in_corners():
    mask = vignette_mask(101, 101, strength=0.4)
    assert mask[50, 50] == pytest.approx(1.0)
    assert mask[0, 0] == pytest.approx(0.6)
    assert mask[0, 0] < mask[50, 0] < mask[50, 50]


def test_grain_is_repeatable_for_the_same_seed():
    gray = np.full((50, 50), 128, np.uint8)
    assert np.array_equal(add_grain(gray, seed=3), add_grain(gray, seed=3))
    assert not np.array_equal(add_grain(gray, seed=3), add_grain(gray, seed=4))


def test_frame_is_black_and_white_and_keeps_aspect_ratio():
    frame = booth_frame(_photo(200, 160), width=80)
    assert frame.ndim == 2
    assert frame.shape == (100, 80)


def test_strip_stacks_every_image_with_border_and_gaps():
    images = [_photo(200, 160), _photo(200, 160, (200, 30, 30)), _photo(100, 160)]
    strip = make_strip(images)
    frame_heights = 2 * round(200 * FRAME_WIDTH / 160) + round(100 * FRAME_WIDTH / 160)
    assert strip.shape == (2 * BORDER + frame_heights + 2 * GAP, FRAME_WIDTH + 2 * BORDER, 3)
    assert np.array_equal(strip[:, :, 0], strip[:, :, 1]) and np.array_equal(strip[:, :, 1], strip[:, :, 2])


def test_strip_is_the_same_every_time_for_the_same_input():
    images = [_photo(), _photo(color=(0, 0, 0))]
    assert np.array_equal(make_strip(images), make_strip(images))


def test_contrast_boost_is_softened_by_mixing_with_the_original():
    ramp = np.tile(np.linspace(100, 140, 64).astype(np.uint8), (64, 1))
    full = boost_contrast(ramp, mix=1.0)
    soft = boost_contrast(ramp, mix=0.5)
    none = boost_contrast(ramp, mix=0.0)
    assert np.array_equal(none, ramp)
    assert np.ptp(ramp) <= np.ptp(soft) <= np.ptp(full)


def test_strip_needs_at_least_one_image():
    with pytest.raises(ValueError):
        make_strip([])
