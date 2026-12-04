import cv2
import numpy as np

from warp_core import apply_displacement, identity_grid, limit_foldover
from region_select import FacePoints, validate_points
from effects import EffectResult

REQUIRED_POINTS = ["chin", "face_left", "face_right"]
EYE_POINTS = ["left_eye", "right_eye"]
PROFILE_EYE_DIST = 0.63
PROFILE_BACK = 0.6
WINK_SIDES = ("left", "right")

SQUINT_RU, SQUINT_RV = 0.42, 0.30
SQUINT_RV_UP = 0.17
BROW_UP = 0.32
BROW_RU, BROW_RV = 0.50, 0.32
BROW_RV_DOWN = 0.22
MAX_SQUINT = 0.55
MAX_BROW_LIFT = 0.6 * BROW_RV
MOUTH_FALLBACK = 0.75
JAW_HALF = 0.85
CHIN_HALF = 0.35
SIDE_RING = 0.6
NECK_RING = 0.8


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def point(points: FacePoints, key: str) -> np.ndarray:
    return np.array(points[key], dtype=np.float32)


def _eye_frame(points: FacePoints):
    left, right = point(points, "left_eye"), point(points, "right_eye")
    eye_dist = float(np.linalg.norm(right - left))
    if eye_dist < 5:
        raise ValueError("left_eye ile right_eye birbirine çok yakın")
    u_hat = (right - left) / eye_dist
    v_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float32)
    return left, right, eye_dist, u_hat, v_hat


def _local(xs, ys, center, u_hat, v_hat):
    px, py = xs - center[0], ys - center[1]
    return px * u_hat[0] + py * u_hat[1], px * v_hat[0] + py * v_hat[1]


def squint_field(xs, ys, eye, eye_dist, u_hat, v_hat, squint: float):
    squint = float(np.clip(squint, 0.0, MAX_SQUINT))
    k = squint / (1.0 - squint)
    u, v = _local(xs, ys, eye, u_hat, v_hat)
    rv = np.where(v < 0, SQUINT_RV_UP, SQUINT_RV) * eye_dist
    s2 = (u / (SQUINT_RU * eye_dist)) ** 2 + (v / rv) ** 2
    weight = np.where(s2 < 1.0, (1.0 - s2) ** 2, 0.0).astype(np.float32)
    dv = v * k * weight
    return (dv * v_hat[0]).astype(np.float32), (dv * v_hat[1]).astype(np.float32), weight


def brow_lift_field(xs, ys, eye, eye_dist, u_hat, v_hat, lift: float):
    lift = float(np.clip(lift, 0.0, MAX_BROW_LIFT)) * eye_dist
    center = eye - v_hat * (BROW_UP * eye_dist)
    u, v = _local(xs, ys, center, u_hat, v_hat)
    rv = np.where(v > 0, BROW_RV_DOWN, BROW_RV) * eye_dist
    s2 = (u / (BROW_RU * eye_dist)) ** 2 + (v / rv) ** 2
    weight = np.where(s2 < 1.0, (1.0 - s2) ** 2, 0.0).astype(np.float32)
    dv = lift * weight
    return (dv * v_hat[0]).astype(np.float32), (dv * v_hat[1]).astype(np.float32), weight


def long_jaw_field(
    points: FacePoints, eye_anchor: np.ndarray, xs, ys, jaw_length: float, jaw_bottom: float,
    back_scale: float = 1.0,
):
    eye_mid = eye_anchor
    axis = point(points, "chin") - eye_mid
    face_len = float(np.linalg.norm(axis))
    if face_len < 10:
        raise ValueError("chin göz hizasına çok yakın")
    v_hat = axis / face_len
    u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
    if "mouth" in points:
        mouth_v = float(np.dot(point(points, "mouth") - eye_mid, v_hat))
    else:
        mouth_v = MOUTH_FALLBACK * face_len
    chin_d = face_len - mouth_v
    if chin_d < 5:
        raise ValueError("mouth noktası çeneye çok yakın")
    halves = [abs(float(np.dot(point(points, k) - eye_mid, u_hat))) for k in ("face_left", "face_right")]
    if min(halves) < 5:
        raise ValueError("face_left / face_right yüzün orta hattına çok yakın")
    back = int(np.argmax(halves))
    halves[back] *= back_scale

    mouth_line = eye_mid + v_hat * mouth_v
    px, py = xs - mouth_line[0], ys - mouth_line[1]
    u = px * u_hat[0] + py * u_hat[1]
    wv = px * v_hat[0] + py * v_hat[1]
    half_side = np.where(u < 0, halves[0], halves[1])

    sl = max(jaw_length, 1.0)
    chin_out = sl * chin_d
    neck_fade = 1.0 - smoothstep(chin_out, chin_out + NECK_RING * chin_d, wv)
    below = wv > 0

    A = chin_out - chin_d
    B = smoothstep(0.0, chin_out, wv) * neck_fade
    w_src = wv - A * B

    e_src = JAW_HALF - (JAW_HALF - CHIN_HALF) * smoothstep(0.0, chin_d, w_src)
    tau = np.clip(wv / chin_out, 0.0, 1.0)
    e_out = JAW_HALF * (1.0 - (1.0 - jaw_bottom) * tau)
    E_src, E_out = e_src * half_side, e_out * half_side

    ratio = 1.0 + (E_src / E_out - 1.0) * neck_fade * below
    inside = np.abs(u) <= E_out
    edge_shift = (E_out - E_src) * neck_fade * below
    outside = 1.0 - smoothstep(E_out, E_out + SIDE_RING * half_side, np.abs(u))
    u_src = np.where(inside, u * ratio, u - np.sign(u) * edge_shift * outside)
    du = u_src - u
    a_h = np.where(inside, 1.0, outside)
    dv = -A * B * a_h
    a = (np.abs(du) / max(float(np.abs(du).max()), 1e-6)).astype(np.float32)
    dx = du * u_hat[0] + dv * v_hat[0]
    dy = du * u_hat[1] + dv * v_hat[1]
    return dx.astype(np.float32), dy.astype(np.float32), np.maximum(a, B * a_h).astype(np.float32)


def apply_sassy(
    image: np.ndarray,
    points: FacePoints,
    jaw_length: float = 1.8,
    jaw_bottom: float = 0.55,
    squint: float = 0.45,
    brow_lift: float = 0.10,
    wink_side: str = "left",
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"Cilveli Yüz efekti için eksik nokta(lar): {missing}")
    eyes = [key for key in EYE_POINTS if key in points]
    if not eyes:
        raise ValueError("Cilveli Yüz efekti için en az bir göz noktası gerekli (left_eye / right_eye)")
    if wink_side not in WINK_SIDES:
        raise ValueError(f"wink_side {WINK_SIDES} içinden biri olmalı")
    jaw_length = float(np.clip(jaw_length, 1.0, 2.2))
    jaw_bottom = float(np.clip(jaw_bottom, 0.3, 1.0))

    h, w = image.shape[:2]
    xs, ys = identity_grid(h, w)

    if len(eyes) == 2:
        mode = "önden"
        left, right, eye_dist, u_hat, v_hat = _eye_frame(points)
        jaw_dx, jaw_dy, jaw_w = long_jaw_field(points, (left + right) / 2.0, xs, ys, jaw_length, jaw_bottom)
        wink_eye, other_eye = (left, right) if wink_side == "left" else (right, left)
        sq_dx, sq_dy, sq_w = squint_field(xs, ys, wink_eye, eye_dist, u_hat, v_hat, squint)
        br_dx, br_dy, br_w = brow_lift_field(xs, ys, other_eye, eye_dist, u_hat, v_hat, brow_lift)
        eye_text = f"{wink_side} göz kısık + öbür kaş kalkık"
    else:
        mode = "profil"
        eye = point(points, eyes[0])
        axis = point(points, "chin") - eye
        eye_chin = float(np.linalg.norm(axis))
        if eye_chin < 10:
            raise ValueError("chin göz noktasına çok yakın")
        v_hat = (axis / eye_chin).astype(np.float32)
        u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
        eye_dist = PROFILE_EYE_DIST * eye_chin
        jaw_dx, jaw_dy, jaw_w = long_jaw_field(points, eye, xs, ys, jaw_length, jaw_bottom, back_scale=PROFILE_BACK)
        sq_dx, sq_dy, sq_w = squint_field(xs, ys, eye, eye_dist, u_hat, v_hat, squint)
        br_dx = br_dy = br_w = np.zeros((h, w), dtype=np.float32)
        eye_text = "görünen göz kısık (kaş kaldırma yok: ikinci göz görünmüyor)"

    dx = jaw_dx + sq_dx + br_dx
    dy = jaw_dy + sq_dy + br_dy
    dx, dy, safety = limit_foldover(dx, dy)
    mask = np.maximum(np.maximum(jaw_w, sq_w), br_w)

    return EffectResult(
        output=apply_displacement(image, dx, dy, border_mode=cv2.BORDER_REFLECT_101),
        dx=dx,
        dy=dy,
        mask=mask,
        techniques=[
            f"geometric transform ({mode} modu): uzun düz çene (uzunluk ×{jaw_length:.2f}, "
            f"taban ×{jaw_bottom:.2f}) + eliptik dikey sıkıştırma / öteleme ({eye_text})",
            "interpolation: bilinear (cv2.remap, ters eşleme)",
            "masking: smoothstep pencereler ve (1-s²)² eliptik ağırlıklar (C1-sürekli geçiş)",
            f"Jacobian kontrolü: katlanma koruması (ölçek={safety:.2f})",
        ],
    )
