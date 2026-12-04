import os

import cv2
import numpy as np

from auto_detect import detect_face_box, detect_face_points, find_neck_bottom, pick_mouth, refine_eye_center
from region_select import validate_points
from effects.gta6 import REQUIRED_POINTS as GTA6_POINTS
from effects.squish import REQUIRED_POINTS as SQUISH_POINTS
from effects.frog import REQUIRED_POINTS as FROG_POINTS

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_images", "training_samples")


def test_detect_face_box_returns_none_on_a_non_face_image():
    noise = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    assert detect_face_box(noise) is None


def test_detect_face_points_returns_empty_dict_on_a_non_face_image():
    noise = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    assert detect_face_points(noise) == {}


def test_find_neck_bottom_locates_a_known_horizontal_edge():
    h, w = 400, 200
    img = np.full((h, w, 3), 200, dtype=np.uint8)
    edge_y = 150
    img[edge_y:, :] = 60
    found = find_neck_bottom(img, x=50, y=0, w=100, h=100, chin_y=100)
    assert abs(found - edge_y) <= 3


def test_pick_mouth_takes_the_largest_in_range_hit_and_ignores_off_center_ones():
    box = (100, 100, 200, 200)
    roi_top = 210
    candidates = [
        (5, 10, 150, 60),
        (0, 0, 30, 15),
        (60, 20, 80, 40),
    ]
    cx, cy, width = pick_mouth(candidates, box, roi_top)
    assert cx == 100 + 5 + 75
    assert cy == roi_top + 10 + 30
    assert width == 150


def test_pick_mouth_returns_none_when_every_hit_is_off_center():
    box = (100, 100, 200, 200)
    assert pick_mouth([(0, 0, 20, 10)], box, roi_top=200) is None


def test_refine_eye_center_moves_from_the_brow_onto_the_round_iris():
    gray = np.full((300, 300), 200, dtype=np.uint8)
    cv2.rectangle(gray, (100, 118), (200, 124), 60, -1)
    cv2.circle(gray, (150, 145), 6, 40, -1)
    face_w = 400
    rx, ry = refine_eye_center(gray, 150, 121, face_w)
    assert abs(rx - 150) <= 2 and abs(ry - 145) <= 2


def test_side_view_photo_is_detected_as_a_profile_with_only_the_visible_eye():
    img = cv2.imread(os.path.join(SAMPLES_DIR, "sample6.jpg"))
    assert img is not None, "expected sample_images/training_samples/sample6.jpg to exist"
    img = cv2.resize(img, None, fx=800 / max(img.shape[:2]), fy=800 / max(img.shape[:2]))

    points = detect_face_points(img)
    assert validate_points(GTA6_POINTS + SQUISH_POINTS + FROG_POINTS, points) == []
    eyes = [k for k in ("left_eye", "right_eye") if k in points]
    assert len(eyes) == 1


def test_detect_face_points_on_a_real_photo_satisfies_both_effects():
    img = cv2.imread(os.path.join(SAMPLES_DIR, "sample4.jpg"))
    assert img is not None, "expected sample_images/training_samples/sample4.jpg to exist"

    points = detect_face_points(img)
    assert validate_points(GTA6_POINTS, points) == []
    assert validate_points(SQUISH_POINTS, points) == []
    assert validate_points(FROG_POINTS + ["left_eye", "right_eye"], points) == []

    h, w = img.shape[:2]
    for x, y in points.values():
        assert 0 <= x <= w
        assert 0 <= y <= h


def test_chin_is_placed_below_the_face_box_bottom_on_a_bearded_face():
    img = cv2.imread(os.path.join(SAMPLES_DIR, "sample1.jpg"))
    img = cv2.resize(img, None, fx=800 / max(img.shape[:2]), fy=800 / max(img.shape[:2]))
    points = detect_face_points(img)
    assert 695 <= points["chin"][1] <= 760
    assert points["neck_top"][1] == points["chin"][1]


def test_refine_eye_center_stays_on_the_iris_instead_of_an_equally_dark_shadow_below():
    gray = np.full((300, 300), 200, dtype=np.uint8)
    cv2.circle(gray, (150, 120), 6, 70, -1)
    cv2.ellipse(gray, (150, 146), (18, 9), 0, 0, 360, 70, -1)
    gray = cv2.GaussianBlur(gray, (0, 0), 3)
    rx, ry = refine_eye_center(gray, 150, 121, 400)
    assert abs(rx - 150) <= 3 and abs(ry - 120) <= 4
