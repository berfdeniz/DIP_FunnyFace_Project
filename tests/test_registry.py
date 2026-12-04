import inspect
import itertools
import os

import cv2
import pytest

from auto_detect import detect_face_points
from effects import run_effect_safely
from effects.registry import EFFECTS, POINT_LABELS, missing_points
from io_utils import resize_to_working_resolution
from warp_core import jacobian_determinant

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_images", "training_samples")


@pytest.mark.parametrize("key", list(EFFECTS))
def test_registry_params_match_the_effect_signature(key):
    spec = EFFECTS[key]
    signature = inspect.signature(spec.fn).parameters
    for param in spec.params:
        assert param.name in signature
        assert signature[param.name].default == param.default
        if param.kind == "float":
            assert param.min <= param.default <= param.max
        if param.kind == "choice":
            assert param.default in param.choices


def test_every_point_has_a_label():
    for spec in EFFECTS.values():
        for key in spec.required_points + spec.any_of_points:
            assert key in POINT_LABELS


def test_missing_points_reports_required_and_any_of_groups():
    spec = EFFECTS["sassy"]
    assert missing_points(spec, {"chin": (0, 0), "face_left": (0, 0), "face_right": (0, 0), "left_eye": (0, 0)}) == []
    assert missing_points(spec, {"chin": (0, 0)}) == ["face_left", "face_right", "left_eye / right_eye"]


@pytest.mark.parametrize("key", list(EFFECTS))
def test_every_slider_extreme_runs_without_folding_on_a_real_photo(key):
    spec = EFFECTS[key]
    img = resize_to_working_resolution(cv2.imread(os.path.join(SAMPLES_DIR, "sample4.jpg")))
    points = detect_face_points(img)
    assert missing_points(spec, points) == []
    floats = [p for p in spec.params if p.kind == "float"]
    for combo in itertools.product(*[(p.min, p.max) for p in floats]):
        result, error = run_effect_safely(spec.fn, img, points, **dict(zip([p.name for p in floats], combo)))
        assert error is None, error
        assert jacobian_determinant(result.dx, result.dy).min() > 0.0
