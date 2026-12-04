import cv2
import numpy as np
import pytest

from effects import run_effect_safely
from effects.gta6 import (
    apply_gta6, clean_lines, is_colour_photo, person_mask, sunset_background, LOGO_MARGIN, LOGO_SHARE,
)

_POINTS = {
    "face_top": (160, 70), "chin": (160, 250), "face_left": (100, 160), "face_right": (220, 160),
    "left_eye": (130, 140), "right_eye": (190, 140),
}


def _portrait(h=400, w=320, colour=True):
    img = np.full((h, w, 3), (120, 120, 120), np.uint8)
    skin = (120, 160, 210) if colour else (170, 170, 170)
    cv2.rectangle(img, (40, 290), (280, h), (90, 60, 40) if colour else (60, 60, 60), -1)
    cv2.ellipse(img, (160, 165), (65, 95), 0, 0, 360, skin, -1)
    cv2.rectangle(img, (135, 240), (185, 300), skin, -1)
    for x in (130, 190):
        cv2.circle(img, (x, 140), 7, (40, 40, 40), -1)
    return img


def test_colour_and_black_and_white_photos_are_told_apart():
    assert is_colour_photo(_portrait())
    assert not is_colour_photo(_portrait(colour=False))


def test_gta6_runs_and_reports_techniques():
    img = _portrait()
    result, error = run_effect_safely(apply_gta6, img, _POINTS)
    assert error is None
    assert result.output.shape == img.shape
    assert len(result.techniques) == 4
    assert not np.array_equal(result.output, img)


def test_sunset_background_replaces_the_backdrop_but_keeps_the_face():
    img = _portrait()
    result = apply_gta6(img, _POINTS, logo="off")
    background = sunset_background(*img.shape[:2])
    assert np.abs(result.output[10, 10].astype(int) - background[10, 10].astype(int)).max() <= 2
    assert result.mask[165, 160] > 0.9
    assert result.mask[10, 10] < 0.1


def test_original_background_keeps_the_whole_frame():
    result = apply_gta6(_portrait(), _POINTS, background="original", logo="off")
    assert np.all(result.mask == 1.0)


def test_logo_only_changes_the_bottom_right_corner():
    img = _portrait()
    with_logo = apply_gta6(img, _POINTS, background="original", logo="on").output
    without = apply_gta6(img, _POINTS, background="original", logo="off").output
    changed = np.argwhere(np.any(with_logo != without, axis=2))
    assert len(changed) > 0
    h, w = img.shape[:2]
    assert changed[:, 1].min() >= w - int(LOGO_SHARE * w) - int(LOGO_MARGIN * w) - 1
    assert changed[:, 0].min() > h // 2


def test_person_mask_is_cached_for_the_same_photo():
    img = _portrait()
    assert person_mask(img, _POINTS) is person_mask(img, _POINTS)


def test_small_ink_specks_are_removed_but_long_lines_stay():
    lines = np.ones((100, 100), np.float32)
    lines[10, 10] = 0.0
    lines[50, 10:90] = 0.0
    cleaned = clean_lines(lines, min_area=12)
    assert cleaned[10, 10] == 1.0
    assert cleaned[50, 50] == 0.0


def test_missing_points_and_bad_choices_are_reported():
    result, error = run_effect_safely(apply_gta6, _portrait(), {"chin": (160, 250)})
    assert result is None and "eksik" in error
    with pytest.raises(ValueError):
        apply_gta6(_portrait(), _POINTS, background="beach")
