import cv2
import numpy as np

from effects import run_effect_safely
from effects.squish import apply_squish
from effects.frog import apply_frog, CHEEK_DOWN, CHEEK_BACK
from warp_core import jacobian_determinant


def _synthetic_face(h=240, w=160):
    gradient = np.linspace(50, 220, h, dtype=np.uint8).reshape(h, 1)
    img = np.tile(gradient, (1, w))
    img[::15, :] = 255
    return np.stack([img, img, img], axis=-1)


_SQUISH_POINTS = {"face_top": (100, 40), "chin": (100, 160), "face_left": (50, 100), "face_right": (150, 100)}


def _line_image(row=None, col=None, size=200):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    if row is not None:
        img[row, :] = 255
    if col is not None:
        img[:, col] = 255
    return img


def test_squish_runs_and_reports_techniques():
    img = _synthetic_face()
    points = {"face_top": (80, 60), "chin": (80, 180), "face_left": (40, 120), "face_right": (120, 120)}
    result, error = run_effect_safely(apply_squish, img, points)
    assert error is None
    assert result.output.shape == img.shape
    assert len(result.techniques) == 4
    assert not np.array_equal(result.output, img)


def test_squish_pulls_a_vertical_line_toward_the_midline():
    out = apply_squish(_line_image(col=60), _SQUISH_POINTS, strength=0.4).output
    found = int(np.argmax(out[100, :, 0]))
    assert 64 < found < 100


def test_squish_follows_a_tilted_face_axis():
    rotated = {"face_top": (40, 100), "chin": (160, 100), "face_left": (100, 150), "face_right": (100, 50)}
    out = apply_squish(_line_image(row=60), rotated, strength=0.4).output
    found = int(np.argmax(out[:, 100, 0]))
    assert 64 < found < 100


def test_squish_uses_each_side_width_separately_instead_of_mirroring():
    points = dict(_SQUISH_POINTS, face_left=(75, 100), face_right=(160, 100))
    mask = apply_squish(_line_image(row=60), points).mask
    assert mask[100, 100 - 60] < mask[100, 100 + 60]


def test_squish_never_folds_the_mapping_over_even_at_extreme_strength():
    result, error = run_effect_safely(apply_squish, _synthetic_face(), {
        "face_top": (80, 60), "chin": (80, 180), "face_left": (40, 120), "face_right": (120, 120),
    }, strength=3.0, bulge=1.5)
    assert error is None
    assert jacobian_determinant(result.dx, result.dy).min() > 0.0


_FROG_POINTS = {
    "left_eye": (75, 80), "right_eye": (125, 80), "chin": (100, 200),
    "face_left": (40, 110), "face_right": (160, 110),
}


def test_frog_runs_and_reports_techniques():
    img = _synthetic_face(h=260, w=200)
    result, error = run_effect_safely(apply_frog, img, _FROG_POINTS)
    assert error is None
    assert result.output.shape == img.shape
    assert len(result.techniques) == 4
    assert not np.array_equal(result.output, img)


def test_frog_with_zero_parameters_is_identity():
    img = _synthetic_face(h=260, w=200)
    result = apply_frog(img, _FROG_POINTS, eye_scale=0.0, jaw_widen=0.0)
    assert np.array_equal(result.output, img)


def test_frog_enlarges_the_eye_round_not_stretched():
    img = np.zeros((260, 200, 3), dtype=np.uint8)
    cv2.circle(img, (75, 80), 6, (255, 255, 255), 1)
    out = apply_frog(img, _FROG_POINTS, eye_scale=0.4, jaw_widen=0.0).output[:, :, 0]
    row, col = out[80, :100], out[:, 75]
    width = np.ptp(np.where(row > 100)[0])
    height = np.ptp(np.where(col > 100)[0])
    assert width > 12 and height > 12
    assert abs(width - height) <= 1


def test_frog_widens_the_jaw_sideways_only():
    img = np.zeros((260, 200, 3), dtype=np.uint8)
    img[:, 60] = 255
    img[:, 140] = 255
    img[200, 90:111] = 255
    out = apply_frog(img, _FROG_POINTS, eye_scale=0.0, jaw_widen=0.2).output[:, :, 0]
    jaw_row = 80 + int(0.8 * 120)
    assert int(np.argmax(out[jaw_row, :100])) < 60
    assert int(np.argmax(out[jaw_row, 100:])) + 100 > 140
    assert int(np.argmax(out[80, :100])) == 60
    assert int(np.argmax(out[150:250, 100])) + 150 == 200


def test_frog_never_folds_the_mapping_over_at_extreme_settings():
    result = apply_frog(_synthetic_face(h=260, w=200), _FROG_POINTS, eye_scale=0.9, eye_radius=0.9, jaw_widen=1.0)
    assert jacobian_determinant(result.dx, result.dy).min() > 0.0


def test_frog_without_any_eye_fails_without_crashing_caller():
    points = {k: v for k, v in _FROG_POINTS.items() if not k.endswith("_eye")}
    result, error = run_effect_safely(apply_frog, _synthetic_face(), points)
    assert result is None and "göz" in error


_PROFILE_POINTS = {
    "right_eye": (130, 80), "chin": (140, 200),
    "face_left": (40, 120), "face_right": (170, 120),
}


def _ring_size(channel, cx, cy, reach):
    row = channel[cy, cx - reach:cx + reach]
    col = channel[cy - reach:cy + reach, cx]
    return np.ptp(np.where(row > 100)[0]), np.ptp(np.where(col > 100)[0])


def test_frog_profile_mode_enlarges_the_visible_eye_round():
    img = np.zeros((260, 200, 3), dtype=np.uint8)
    cv2.circle(img, (130, 80), 6, (255, 255, 255), 1)
    out = apply_frog(img, _PROFILE_POINTS, cheek_scale=0.0).output[:, :, 0]
    width, height = _ring_size(out, 130, 80, 30)
    assert width > 12 and height > 12
    assert abs(width - height) <= 1


def test_frog_profile_mode_inflates_the_cheek_behind_and_below_the_eye():
    eye, chin = np.array([130.0, 80.0]), np.array([140.0, 200.0])
    eye_chin = float(np.linalg.norm(chin - eye))
    down = (chin - eye) / eye_chin
    back = -np.array([down[1], -down[0]])
    cx, cy = (eye + down * CHEEK_DOWN * eye_chin + back * CHEEK_BACK * eye_chin).round().astype(int)
    assert cx < 130 and cy > 80

    img = np.zeros((260, 200, 3), dtype=np.uint8)
    cv2.circle(img, (int(cx), int(cy)), 8, (255, 255, 255), 1)
    out = apply_frog(img, _PROFILE_POINTS, eye_scale=0.0, cheek_scale=0.5).output[:, :, 0]
    width, height = _ring_size(out, int(cx), int(cy), 40)
    assert width > 16 and height > 16
    assert abs(width - height) <= 2


def test_frog_profile_mode_does_not_widen_the_jaw():
    img = _synthetic_face(h=260, w=200)
    a = apply_frog(img, _PROFILE_POINTS, jaw_widen=0.0).output
    b = apply_frog(img, _PROFILE_POINTS, jaw_widen=0.8).output
    assert np.array_equal(a, b)


def test_frog_three_quarter_view_widens_both_cheeks_outward():
    img = _synthetic_face(h=260, w=220)
    points = {"right_eye": (130, 80), "chin": (120, 200), "face_top": (120, 20),
              "face_left": (40, 120), "face_right": (190, 120)}
    result = apply_frog(img, points, eye_scale=0.0, cheek_scale=0.6)
    assert result.dx[150, 45] > 1.0
    assert result.dx[150, 185] < -1.0
    assert "yarı profil" in result.techniques[0]


def test_frog_side_profile_keeps_a_single_cheek_bulge():
    result = apply_frog(_synthetic_face(h=260, w=200), _PROFILE_POINTS, eye_scale=0.0)
    assert "profil modu" in result.techniques[0] and "yarı" not in result.techniques[0]
