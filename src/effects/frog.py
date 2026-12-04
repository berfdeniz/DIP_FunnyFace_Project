import cv2
import numpy as np

from warp_core import apply_displacement, identity_grid, limit_foldover
from region_select import FacePoints, validate_points
from effects import EffectResult

REQUIRED_POINTS = ["chin", "face_left", "face_right"]
EYE_POINTS = ["left_eye", "right_eye"]

_EYE_DIST_PER_EYE_CHIN = 0.63
CHEEK_DOWN, CHEEK_BACK = 0.65, 0.2
THREE_QUARTER_RATIO = 0.5
CHEEK_PUSH = 0.5
BACK_REACH = 1.6
JAW_WINDOW = (0.35, 0.8, 0.8, 1.25)
CHEEK_WINDOW = (0.2, 0.55, 0.65, 1.3)
JAW_REACH = (0.3, 0.85)
CHEEK_REACH = (0.15, 0.7)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _radial_bulge(xs: np.ndarray, ys: np.ndarray, center: np.ndarray, radius: float, k: float):
    px, py = xs - center[0], ys - center[1]
    s2 = (px * px + py * py) / (radius * radius)
    inside = s2 < 1.0
    shrink = np.where(inside, k * (1.0 - s2) ** 2, 0.0)
    return -px * shrink, -py * shrink, np.where(inside, (1.0 - s2) ** 2, 0.0)


def _point(points: FacePoints, key: str) -> np.ndarray:
    return np.array(points[key], dtype=np.float32)


def _side_push(points: FacePoints, eye_mid: np.ndarray, chin: np.ndarray, xs: np.ndarray, ys: np.ndarray,
               amount: float, window: tuple[float, float, float, float], reach: tuple[float, float] = JAW_REACH,
               back_reach: float = 1.0):
    axis = chin - eye_mid
    face_len = float(np.linalg.norm(axis))
    if face_len < 10:
        raise ValueError("chin göz hizasına çok yakın")
    v_hat = axis / face_len
    u_hat = np.array([v_hat[1], -v_hat[0]], dtype=np.float32)
    half_left = abs(float(np.dot(_point(points, "face_left") - eye_mid, u_hat)))
    half_right = abs(float(np.dot(_point(points, "face_right") - eye_mid, u_hat)))
    if min(half_left, half_right) < 5:
        raise ValueError("face_left / face_right yüzün orta hattına çok yakın")
    push_left, push_right = half_left, half_right
    if half_left >= half_right:
        half_left *= back_reach
    else:
        half_right *= back_reach

    px, py = xs - eye_mid[0], ys - eye_mid[1]
    u = px * u_hat[0] + py * u_hat[1]
    nv = (px * v_hat[0] + py * v_hat[1]) / face_len
    side = np.where(u >= 0, 1.0, -1.0)
    half = np.where(u >= 0, half_right, half_left)
    nu = np.abs(u) / half

    up_start, up_end, down_start, down_end = window
    vertical = _smoothstep(up_start, up_end, nv) * (1.0 - _smoothstep(down_start, down_end, nv))
    horizontal = _smoothstep(reach[0], reach[1], nu) * (1.0 - _smoothstep(0.85, 1.8, nu))
    weight = (vertical * horizontal).astype(np.float32)
    push = -side * amount * np.where(u >= 0, push_right, push_left) * weight
    return (push * u_hat[0]).astype(np.float32), (push * u_hat[1]).astype(np.float32), weight


def _profile_sides(points: FacePoints, eye: np.ndarray, chin: np.ndarray, eye_chin: float):
    down = (chin - eye) / eye_chin
    across = np.array([down[1], -down[0]], dtype=np.float32)
    proj_left = float(np.dot(_point(points, "face_left") - eye, across))
    proj_right = float(np.dot(_point(points, "face_right") - eye, across))
    back_proj, front_proj = (proj_left, proj_right) if abs(proj_left) > abs(proj_right) else (proj_right, proj_left)
    return down, across * np.sign(back_proj), abs(front_proj) >= THREE_QUARTER_RATIO * abs(back_proj)


def _midline_at_eye_level(points: FacePoints, eye: np.ndarray, chin: np.ndarray) -> np.ndarray:
    top = _point(points, "face_top") if "face_top" in points else np.array([chin[0], eye[1] - 1.0], np.float32)
    span = chin[1] - top[1]
    t = (eye[1] - top[1]) / span if abs(span) > 1e-6 else 0.0
    return (top + (chin - top) * t).astype(np.float32)


def apply_frog(
    image: np.ndarray,
    points: FacePoints,
    eye_scale: float = 0.45,
    eye_radius: float = 0.42,
    jaw_widen: float = 0.25,
    cheek_scale: float = 0.55,
    cheek_radius: float = 0.5,
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"Kurbağa efekti için eksik nokta(lar): {missing}")
    eyes = [_point(points, key) for key in EYE_POINTS if key in points]
    if not eyes:
        raise ValueError("Kurbağa efekti için en az bir göz noktası gerekli (left_eye / right_eye)")

    chin = _point(points, "chin")
    h, w = image.shape[:2]
    xs, ys = identity_grid(h, w)
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)

    bulges = []
    if len(eyes) == 2:
        mode = "önden"
        eye_dist = float(np.linalg.norm(eyes[1] - eyes[0]))
        if eye_dist < 5:
            raise ValueError("left_eye ile right_eye birbirine çok yakın")
        bulges += [(eye, eye_radius * eye_dist, eye_scale) for eye in eyes]
        jaw_dx, jaw_dy, jaw_mask = _side_push(points, (eyes[0] + eyes[1]) / 2.0, chin, xs, ys, jaw_widen, JAW_WINDOW)
        dx, dy, mask = dx + jaw_dx, dy + jaw_dy, np.maximum(mask, jaw_mask)
    else:
        mode = "profil"
        eye = eyes[0]
        eye_chin = float(np.linalg.norm(chin - eye))
        if eye_chin < 10:
            raise ValueError("chin göz noktasına çok yakın")
        bulges.append((eye, eye_radius * _EYE_DIST_PER_EYE_CHIN * eye_chin, eye_scale))
        down, back, three_quarter = _profile_sides(points, eye, chin, eye_chin)
        if three_quarter:
            mode = "yarı profil"
            amount = CHEEK_PUSH * float(np.clip(cheek_scale, 0.0, 0.9))
            push_dx, push_dy, push_mask = _side_push(
                points, _midline_at_eye_level(points, eye, chin), chin, xs, ys, amount, CHEEK_WINDOW, CHEEK_REACH, BACK_REACH
            )
            dx, dy, mask = dx + push_dx, dy + push_dy, np.maximum(mask, push_mask)
        else:
            center = eye + down * CHEEK_DOWN * eye_chin + back * CHEEK_BACK * eye_chin
            bulges.append((center, cheek_radius * eye_chin, cheek_scale))

    for center, radius, k in bulges:
        bdx, bdy, bmask = _radial_bulge(xs, ys, center, radius, float(np.clip(k, 0.0, 0.9)))
        dx, dy, mask = dx + bdx, dy + bdy, np.maximum(mask, bmask)

    dx, dy, safety_scale = limit_foldover(dx.astype(np.float32), dy.astype(np.float32))

    second = {
        "önden": "yatay itme (çene genişletme)",
        "yarı profil": "iki yana yatay itme (yanak genişletme)",
        "profil": "dairesel büyüteç (yanak)",
    }[mode]
    return EffectResult(
        output=apply_displacement(image, dx, dy, border_mode=cv2.BORDER_REFLECT_101),
        dx=dx,
        dy=dy,
        mask=mask,
        techniques=[
            f"geometric transform ({mode} modu): dairesel radyal büyüteç (göz) + {second}",
            "interpolation: bilinear (cv2.remap, ters eşleme)",
            "masking: (1-r²)² radyal ağırlık ve smoothstep pencereler (C1-sürekli geçiş)",
            f"Jacobian kontrolü: katlanma koruması (ölçek={safety_scale:.2f})",
        ],
    )
