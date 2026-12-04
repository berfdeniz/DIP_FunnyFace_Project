import cv2
import numpy as np

from effects import run_effect_safely
from effects.sassy import apply_sassy
from warp_core import jacobian_determinant

_POINTS = {
    "left_eye": (115, 170), "right_eye": (185, 170), "chin": (150, 320),
    "face_left": (75, 230), "face_right": (225, 230),
}
_D = 70.0


def _textured(h=400, w=300):
    rng = np.random.default_rng(5)
    return cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (5, 5), 0)


def _scaled(points, f):
    return {k: (x * f, y * f) for k, (x, y) in points.items()}


def _vertical_squeeze(result, x, y):
    return 1.0 + np.gradient(result.dy, axis=0)[y, x]


def test_sassy_runs_and_reports_techniques():
    img = _textured()
    result, error = run_effect_safely(apply_sassy, img, _POINTS)
    assert error is None, error
    assert result.output.shape == img.shape
    assert not np.array_equal(result.output, img)
    assert len(result.techniques) == 4


def test_sassy_missing_point_fails_without_crashing_caller():
    points = {k: v for k, v in _POINTS.items() if k != "face_right"}
    result, error = run_effect_safely(apply_sassy, _textured(), points)
    assert result is None and "face_right" in error


def test_sassy_rejects_unknown_wink_side():
    result, error = run_effect_safely(apply_sassy, _textured(), _POINTS, wink_side="both")
    assert result is None and "wink_side" in error


def test_winking_eye_is_squeezed_and_the_other_eye_is_not():
    result = apply_sassy(_textured(), _POINTS, wink_side="left", squint=0.45)
    assert _vertical_squeeze(result, 115, 170) > 1.6
    assert abs(_vertical_squeeze(result, 185, 170) - 1.0) < 0.1


def test_other_brow_is_lifted():
    result = apply_sassy(_textured(), _POINTS, wink_side="left", brow_lift=0.10)
    brow_y = int(170 - 0.32 * _D)
    assert result.dy[brow_y, 185] > 0.09 * _D
    assert abs(result.dy[170, 185]) < 0.5
    assert abs(result.dy[brow_y, 115]) < 1.0


def test_wink_side_right_mirrors_left():
    left = apply_sassy(_textured(), _POINTS, wink_side="left")
    right = apply_sassy(_textured(), _POINTS, wink_side="right")
    assert np.allclose(right.dy[:, 1:300], left.dy[:, 1:300][:, ::-1], atol=0.5)
    assert np.allclose(right.dx[:, 1:300], -left.dx[:, 1:300][:, ::-1], atol=0.5)


_MOUTH_Y, _CHIN_D = 282, 37.5


def test_long_jaw_lengthens_the_chin_by_jaw_length():
    result = apply_sassy(_textured(), _POINTS, jaw_length=1.8)
    out_y = int(round(_MOUTH_Y + 0.5 + 1.8 * _CHIN_D))
    assert abs((out_y + result.dy[out_y, 150]) - 320) < 2.0


def test_long_jaw_scales_each_row_uniformly_inside_the_outline():
    result = apply_sassy(_textured(), _POINTS)
    y = int(_MOUTH_Y + 0.5 * 1.8 * _CHIN_D)
    ratios = [(result.dx[y, 150 + d]) / d for d in (6, 12, 18, 24)]
    assert max(ratios) - min(ratios) < 0.02


def test_long_jaw_bottom_edge_samples_the_original_chin_outline():
    result = apply_sassy(_textured(), _POINTS, jaw_length=1.8, jaw_bottom=0.55)
    y = int(_MOUTH_Y + 1.8 * _CHIN_D) - 1
    u_out = int(round(0.85 * 0.55 * 75))
    u_src = u_out + result.dx[y, 150 + u_out]
    assert abs(u_src - 0.35 * 75) < 2.5


def test_long_jaw_does_not_widen_the_face():
    result = apply_sassy(_textured(), _POINTS)
    y = int(_MOUTH_Y + 0.9 * 1.8 * _CHIN_D)
    x = int(150 + 0.85 * 75 + 2)
    assert x + result.dx[y, x] - 150 > 0.35 * 75


def test_long_jaw_keeps_the_mouth_nose_and_neck():
    img = _textured()
    result = apply_sassy(img, _POINTS)
    for x in (150, 150 - 28, 150 + 28):
        assert np.hypot(result.dx[_MOUTH_Y, x], result.dy[_MOUTH_Y, x]) < 1.0
    nose_y = 240
    assert np.hypot(result.dx[nose_y, 150], result.dy[nose_y, 150]) < 0.5
    assert np.array_equal(result.output[388:], img[388:])


def test_sassy_never_folds_even_at_maximum_settings():
    result = apply_sassy(_textured(), _POINTS, jaw_length=2.2, jaw_bottom=0.3, squint=0.55, brow_lift=0.19)
    assert jacobian_determinant(result.dx, result.dy).min() > 0.0


def test_sassy_is_resolution_independent():
    small = apply_sassy(_textured(), _POINTS)
    big = apply_sassy(_textured(800, 600), _scaled(_POINTS, 2))
    for x, y in [(115, 170), (185, 148), (205, 336), (95, 336), (150, 350)]:
        assert abs(big.dx[2 * y, 2 * x] - 2 * small.dx[y, x]) < 1.0
        assert abs(big.dy[2 * y, 2 * x] - 2 * small.dy[y, x]) < 1.0


def test_sassy_works_on_a_tilted_face():
    c = np.array([150.0, 220.0])
    a = np.radians(20)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tilted = {k: tuple(rot @ (np.array(v) - c) + c) for k, v in _POINTS.items()}
    result = apply_sassy(_textured(), tilted, wink_side="left")
    ex, ey = (int(round(t)) for t in tilted["left_eye"])
    probe = (ex + int(round(-np.sin(a) * 10)), ey + int(round(np.cos(a) * 10)))
    d = np.array([result.dx[probe[1], probe[0]], result.dy[probe[1], probe[0]]])
    face_down = np.array([-np.sin(a), np.cos(a)])
    assert np.linalg.norm(d) > 1.0
    assert abs(np.dot(d / np.linalg.norm(d), face_down)) > 0.95


_PROFILE = {"right_eye": (190, 170), "chin": (200, 320), "face_left": (60, 240), "face_right": (240, 240)}


def test_profile_mode_runs_with_a_single_eye():
    result, error = run_effect_safely(apply_sassy, _textured(), _PROFILE)
    assert error is None, error
    assert "profil" in result.techniques[0]


def test_profile_mode_squints_the_visible_eye_and_lifts_no_brow():
    result = apply_sassy(_textured(), _PROFILE, squint=0.45, brow_lift=0.16)
    assert _vertical_squeeze(result, 190, 170) > 1.6
    eye_dist = 0.63 * np.hypot(10, 150)
    brow_y = int(170 - 0.32 * eye_dist)
    assert np.abs(result.dy[: brow_y - 30]).max() < 1e-3


def test_profile_mode_lengthens_the_jaw():
    result = apply_sassy(_textured(), _PROFILE, jaw_length=1.8)
    assert np.abs(result.dy[300:360, 180:220]).max() > 10


def test_sassy_needs_at_least_one_eye():
    points = {k: v for k, v in _PROFILE.items() if k != "right_eye"}
    result, error = run_effect_safely(apply_sassy, _textured(), points)
    assert result is None and "göz" in error


def test_squint_leaves_the_brow_of_the_winking_eye_in_place():
    result = apply_sassy(_textured(), _POINTS, wink_side="left", squint=0.45, brow_lift=0.0)
    brow_y = int(170 - 0.32 * _D)
    assert abs(result.dy[brow_y, 115]) < 0.5
