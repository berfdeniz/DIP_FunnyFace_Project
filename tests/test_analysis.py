import numpy as np

from analysis import (
    displacement_magnitude, displacement_heatmap, draw_displacement_vectors,
    compare_interpolation_methods, interpolation_zoom, summarize_effect,
)
from effects import EffectResult


def test_displacement_magnitude_is_pythagorean():
    dx = np.array([[3.0, 0.0]], dtype=np.float32)
    dy = np.array([[4.0, 0.0]], dtype=np.float32)
    mag = displacement_magnitude(dx, dy)
    assert np.isclose(mag[0, 0], 5.0)
    assert np.isclose(mag[0, 1], 0.0)


def test_displacement_heatmap_shape_and_dtype():
    dx = np.zeros((40, 40), dtype=np.float32)
    dy = np.linspace(0, 50, 40 * 40, dtype=np.float32).reshape(40, 40)
    heat = displacement_heatmap(dx, dy)
    assert heat.shape == (40, 40, 3)
    assert heat.dtype == np.uint8


def test_displacement_heatmap_handles_all_zero_field():
    dx = np.zeros((20, 20), dtype=np.float32)
    dy = np.zeros((20, 20), dtype=np.float32)
    heat = displacement_heatmap(dx, dy)
    assert heat.shape == (20, 20, 3)
    assert np.unique(heat.reshape(-1, 3), axis=0).shape[0] == 1


def test_draw_displacement_vectors_is_noop_on_zero_field():
    img = np.full((60, 60, 3), 100, dtype=np.uint8)
    dx = np.zeros((60, 60), dtype=np.float32)
    dy = np.zeros((60, 60), dtype=np.float32)
    out = draw_displacement_vectors(img, dx, dy)
    assert np.array_equal(out, img)


def test_draw_displacement_vectors_points_in_the_apparent_motion_direction():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    dx = np.zeros((100, 100), dtype=np.float32)
    dy = np.full((100, 100), 30.0, dtype=np.float32)
    out = draw_displacement_vectors(img, dx, dy, step=100, max_arrow_length=20.0)
    drawn = np.any(out > 0, axis=2)
    assert drawn[:50, :].any()
    assert not drawn[51:, :].any()


def test_draw_displacement_vectors_changes_image_with_real_field():
    img = np.full((60, 60, 3), 100, dtype=np.uint8)
    dx = np.zeros((60, 60), dtype=np.float32)
    dy = np.full((60, 60), 15.0, dtype=np.float32)
    out = draw_displacement_vectors(img, dx, dy, step=10)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)


def test_compare_interpolation_methods_returns_all_three_same_shape():
    img = np.random.randint(0, 255, (30, 30, 3), dtype=np.uint8)
    dx = np.zeros((30, 30), dtype=np.float32)
    dy = np.full((30, 30), 5.0, dtype=np.float32)
    results = compare_interpolation_methods(img, dx, dy)
    assert set(results.keys()) == {"nearest", "bilinear", "bicubic"}
    for out in results.values():
        assert out.shape == img.shape


def test_interpolation_zoom_crops_around_the_largest_movement():
    img = np.random.randint(0, 255, (100, 120, 3), dtype=np.uint8)
    dx = np.zeros((100, 120), dtype=np.float32)
    dy = np.zeros((100, 120), dtype=np.float32)
    dy[90, 110] = 6.0
    crops = interpolation_zoom(img, dx, dy, size=40, zoom=3)
    assert set(crops) == {"nearest", "bilinear", "bicubic"}
    for crop in crops.values():
        assert crop.shape == (120, 120, 3)
    assert np.array_equal(crops["nearest"][0, 0], img[60, 80])


def test_summarize_effect_reports_techniques_and_numbers():
    h, w = 50, 50
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    dy[:, :10] = 20.0
    mask = np.zeros((h, w), dtype=np.float32)
    mask[:, :10] = 1.0
    result = EffectResult(
        output=np.zeros((h, w, 3), dtype=np.uint8),
        dx=dx, dy=dy, mask=mask,
        techniques=["geometric transform: test", "interpolation: bilinear"],
    )
    summary = summarize_effect(result)
    assert "geometric transform: test" in summary
    assert "interpolation: bilinear" in summary
    assert "20.0 px" in summary
    assert "%20.0" in summary
