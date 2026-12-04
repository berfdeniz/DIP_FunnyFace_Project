import numpy as np
import pytest

from effects.slime import (
    DRAG, MAX_DEPTH, PRESS, WOBBLE_AMPLITUDE, SlimeField, apply_slime, brush_radius, drag_substeps,
    press_depth, settle_time, wobble_factor,
)
from warp_core import jacobian_determinant


def _checker(h=120, w=160):
    ys, xs = np.mgrid[0:h, 0:w]
    img = (((xs // 8) + (ys // 8)) % 2 * 200 + 30).astype(np.uint8)
    return np.stack([img, img, img], axis=-1)


def test_new_field_leaves_image_unchanged():
    img = _checker()
    result = apply_slime(img, SlimeField(*img.shape[:2]))
    assert np.array_equal(result.output, img)


def test_zero_press_and_no_movement_change_nothing():
    field = SlimeField(100, 100)
    field.apply_stroke({"radius": 30, "ops": [[PRESS, 50, 50, 0.0], [DRAG, 50, 50, 50, 50]]})
    assert np.abs(field.dx).max() == 0 and np.abs(field.dy).max() == 0


def test_press_samples_away_from_the_finger_so_content_shrinks_inward():
    field = SlimeField(100, 100)
    field.press((50, 50), 30, 0.3)
    assert field.dx[50, 50] == pytest.approx(0) and field.dy[50, 50] == pytest.approx(0)
    assert field.dx[50, 60] > 0 and field.dx[50, 40] < 0
    assert field.dy[60, 50] > 0 and field.dy[40, 50] < 0


def test_drag_carries_the_pressed_pixel_along_the_path():
    field = SlimeField(120, 200)
    field.drag((80, 60), (110, 60), radius=40)
    assert field.dx[60, 110] < -20
    assert abs(field.dy[60, 110]) < 1e-3


def test_long_drag_is_split_into_short_steps():
    steps = list(drag_substeps((0, 0), (100, 0), radius=50))
    assert len(steps) == 10
    assert steps[0][0] == (0, 0) and steps[-1][1] == (100, 0)
    assert all(b[0] - a[0] <= 10 + 1e-9 for a, b in steps)


def test_deformation_behind_the_pointer_stays_and_strokes_accumulate():
    field = SlimeField(160, 240)
    field.drag((40, 80), (80, 80), radius=30)
    behind = field.dx[80, 80].copy()
    field.drag((80, 80), (200, 80), radius=30)
    assert abs(field.dx[80, 80]) > 1
    assert field.dx[80, 80] != pytest.approx(behind)

    before = field.dx.copy()
    field.apply_stroke({"radius": 30, "ops": [[DRAG, 120, 40, 120, 120]]})
    assert not np.allclose(field.dx, before)


def test_press_deepens_while_held():
    assert 0 < press_depth(1.0, 0.0) < press_depth(1.0, 0.3) < press_depth(1.0, 5.0) <= MAX_DEPTH
    assert press_depth(0.0, 5.0) == 0.0


def test_each_brush_step_is_fold_free():
    radius = 60.0
    deepest = SlimeField(200, 200)
    deepest.press((100, 100), radius, press_depth(1.0, 10.0))
    assert jacobian_determinant(deepest.dx, deepest.dy).min() > 0
    longest = SlimeField(200, 200)
    (a, b), = drag_substeps((100, 100), (100 + 0.2 * radius, 100), radius)
    longest.drag(a, b, radius)
    assert jacobian_determinant(longest.dx, longest.dy).min() > 0


def test_heavy_kneading_stays_finite():
    h, w = 160, 200
    radius = brush_radius(h, w, 0.35)
    field = SlimeField(h, w)
    field.press((100, 80), radius, press_depth(1.0, 10.0))
    for _ in range(4):
        field.drag((40, 40), (160, 120), radius)
        field.drag((160, 40), (40, 120), radius)
    assert np.isfinite(field.dx).all() and np.isfinite(field.dy).all()
    assert apply_slime(_checker(h, w), field).output.shape == (h, w, 3)


def test_kneading_does_not_blur_untouched_areas():
    img = _checker()
    field = SlimeField(*img.shape[:2])
    for _ in range(20):
        field.drag((40, 60), (60, 60), radius=10)
    out = apply_slime(img, field).output
    assert np.array_equal(out[:, 120:], img[:, 120:])


def test_result_reports_techniques():
    img = _checker()
    field = SlimeField(*img.shape[:2])
    field.drag((60, 60), (90, 60), radius=20)
    result = apply_slime(img, field)
    assert result.output.shape == img.shape
    assert not np.array_equal(result.output, img)
    assert len(result.techniques) == 4


def test_wobble_starts_without_a_jump_swings_both_ways_and_settles():
    assert wobble_factor(0.0, 3.0, 0.35) == pytest.approx(0.0)
    t = np.linspace(0, settle_time(0.35), 2000)
    k = wobble_factor(t, 3.0, 0.35)
    assert k.min() < 0 < k.max()
    assert np.abs(k).max() <= WOBBLE_AMPLITUDE
    assert abs(wobble_factor(settle_time(0.35), 3.0, 0.35)) <= WOBBLE_AMPLITUDE * 0.005 + 1e-9
