import cv2
import numpy as np

from region_select import FacePoints

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
_eye_cascades = [
    cv2.CascadeClassifier(cv2.data.haarcascades + name)
    for name in (
        "haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml",
        "haarcascade_lefteye_2splits.xml", "haarcascade_righteye_2splits.xml",
    )
]
_PARTNER_MIN_SCORE = 0.5
_mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
CHIN_OFFSET = 0.06
EYE_DISTANCE_PENALTY = 1.0


def _to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def detect_face_box(image: np.ndarray) -> tuple[int, int, int, int] | None:
    faces = _face_cascade.detectMultiScale(_to_gray(image), scaleFactor=1.05, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return tuple(max(faces, key=lambda f: f[2] * f[3]))


def detect_profile_box(image: np.ndarray) -> tuple[tuple[int, int, int, int], int] | None:
    gray = _to_gray(image)
    width = gray.shape[1]
    found = []
    for facing, img in ((-1, gray), (1, cv2.flip(gray, 1))):
        for x, y, w, h in _profile_cascade.detectMultiScale(img, scaleFactor=1.05, minNeighbors=5, minSize=(60, 60)):
            box = (int(x), int(y), int(w), int(h)) if facing == -1 else (int(width - x - w), int(y), int(w), int(h))
            found.append((box, facing))
    if not found:
        return None
    return max(found, key=lambda f: f[0][2] * f[0][3])


def cluster_eye_hits(hits: list[tuple[float, float, float]]) -> list[tuple[float, float, float, int]]:
    clusters: list[list[tuple[float, float, float]]] = []
    for hit in hits:
        for group in clusters:
            gx, gy, gs = np.mean(group, axis=0)
            if np.hypot(hit[0] - gx, hit[1] - gy) < 0.5 * max(gs, hit[2]):
                group.append(hit)
                break
        else:
            clusters.append([hit])
    merged = [(*np.mean(g, axis=0), len(g)) for g in clusters]
    return sorted(((float(cx), float(cy), float(s), n) for cx, cy, s, n in merged), key=lambda c: (-c[3], -c[2]))


def pick_eye_pair(clusters, face_w: float) -> list[tuple[float, float, float, int]]:
    best, best_votes = None, -1
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            a, b = clusters[i], clusters[j]
            if 0.2 * face_w <= abs(a[0] - b[0]) <= 0.65 * face_w and abs(a[1] - b[1]) <= 0.2 * face_w:
                if a[3] + b[3] > best_votes:
                    best, best_votes = [a, b], a[3] + b[3]
    if best is not None:
        return best
    return clusters[:1]


def find_partner_eye(
    gray: np.ndarray, eye: tuple[float, float, float, int], box: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    x, y, w, h = box
    ex, ey, size, _ = eye
    half = max(4, int(size * 0.4))
    x0, y0 = int(ex) - half, int(ey) - half
    if x0 < 0 or y0 < 0 or x0 + 2 * half > gray.shape[1] or y0 + 2 * half > gray.shape[0]:
        return None
    template = cv2.flip(gray[y0:y0 + 2 * half, x0:x0 + 2 * half], 1)

    direction = 1 if ex < x + w / 2.0 else -1
    near, far = ex + direction * 0.2 * w, ex + direction * 0.65 * w
    sx0, sx1 = int(min(near, far)) - half, int(max(near, far)) + half
    sy0, sy1 = int(ey - 0.15 * w) - half, int(ey + 0.15 * w) + half
    sx0, sy0 = max(0, sx0), max(0, sy0)
    sx1, sy1 = min(gray.shape[1], sx1), min(gray.shape[0], sy1)
    region = gray[sy0:sy1, sx0:sx1]
    if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
        return None

    scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(scores)
    if best < _PARTNER_MIN_SCORE:
        return None
    return float(sx0 + bx + half), float(sy0 + by + half)


def refine_eye_center(gray: np.ndarray, cx: float, cy: float, face_w: float) -> tuple[float, float]:
    size = 0.22 * face_w
    x0, x1 = int(cx - 0.15 * size), int(cx + 0.15 * size)
    y0, y1 = int(cy - 0.15 * size), int(cy + 0.5 * size)
    best = None
    for fraction in (0.05, 0.07, 0.1):
        sigma = max(1.0, fraction * size)
        pad = int(3 * sigma) + 1
        if x0 - pad < 0 or y0 - pad < 0 or x1 + pad > gray.shape[1] or y1 + pad > gray.shape[0]:
            return cx, cy
        patch = gray[y0 - pad:y1 + pad, x0 - pad:x1 + pad].astype(np.float32)
        log = cv2.Laplacian(cv2.GaussianBlur(patch, (0, 0), sigma), cv2.CV_32F) * sigma * sigma
        log = log[pad:-pad, pad:-pad]
        rows, cols = np.mgrid[0:log.shape[0], 0:log.shape[1]]
        distance = np.hypot(x0 + cols - cx, y0 + rows - cy) / size
        log = log - EYE_DISTANCE_PENALTY * distance * max(float(log.max()), 0.0)
        py, px = np.unravel_index(int(np.argmax(log)), log.shape)
        if best is None or log[py, px] > best[0]:
            best = (log[py, px], px, py)
    return float(x0 + best[1]), float(y0 + best[2])


def _eye_hits(gray: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[float, float, float]]:
    x, y, w, h = box
    top = y + int(h * 0.15)
    roi = gray[top:y + int(h * 0.6), x:x + w]
    min_dim, max_dim = max(10, int(w * 0.1)), max(12, int(w * 0.4))
    hits = []
    for cascade in _eye_cascades:
        for ex, ey, ew, eh in cascade.detectMultiScale(roi, 1.05, 3, minSize=(min_dim, min_dim), maxSize=(max_dim, max_dim)):
            hits.append((x + ex + ew / 2.0, top + ey + eh / 2.0, float(ew)))
    return hits


def detect_profile_eye(image: np.ndarray, box: tuple[int, int, int, int], facing: int) -> tuple[float, float] | None:
    x, y, w, h = box
    hits = _eye_hits(cv2.equalizeHist(_to_gray(image)), box)
    front = [c for c in cluster_eye_hits(hits) if (c[0] - (x + w / 2.0)) * facing > 0]
    if not front:
        return None
    return refine_eye_center(_to_gray(image), front[0][0], front[0][1], w)


def detect_eyes(image: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[float, float]]:
    x, y, w, h = box
    gray = cv2.equalizeHist(_to_gray(image))
    hits = _eye_hits(gray, box)
    if not hits:
        return []

    chosen = pick_eye_pair(cluster_eye_hits(hits), w)
    centers = [(c[0], c[1]) for c in chosen]
    if len(chosen) == 1:
        partner = find_partner_eye(gray, chosen[0], box)
        if partner is not None:
            centers.append(partner)
    raw = _to_gray(image)
    return sorted(refine_eye_center(raw, ex, ey, w) for ex, ey in centers)


def pick_mouth(
    candidates, box: tuple[int, int, int, int], roi_top: int,
) -> tuple[float, float, float] | None:
    x, _, w, _ = box
    best = None
    for (mx, my, mw, mh) in candidates:
        cx = x + mx + mw / 2.0
        if not (x + w * 0.2 <= cx <= x + w * 0.8):
            continue
        if best is None or mw * mh > best[2] * best[3]:
            best = (mx, my, mw, mh)
    if best is None:
        return None
    mx, my, mw, mh = best
    return x + mx + mw / 2.0, roi_top + my + mh / 2.0, float(mw)


def detect_mouth(image: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float] | None:
    x, y, w, h = box
    gray = _to_gray(image)
    roi_top = y + int(h * 0.55)
    roi = gray[roi_top:min(gray.shape[0], y + int(h * 1.05)), x:x + w]
    if roi.size == 0:
        return None
    hits = _mouth_cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=20, minSize=(int(w * 0.2), int(h * 0.08)))
    return pick_mouth(hits, box, roi_top)


def find_neck_bottom(image: np.ndarray, x: int, y: int, w: int, h: int, chin_y: int) -> int:
    gray = _to_gray(image)
    img_h = gray.shape[0]
    search_top = chin_y
    search_bottom = min(img_h - 1, chin_y + int(h * 1.2))
    if search_bottom - search_top < 2:
        return min(img_h - 1, chin_y + max(int(h * 0.3), 2))

    strip_x0 = max(0, x + w // 4)
    strip_x1 = min(gray.shape[1], x + 3 * w // 4)
    strip = gray[search_top:search_bottom, strip_x0:strip_x1]
    if strip.shape[0] < 2 or strip.shape[1] < 1:
        return search_bottom

    grad_y = cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3)
    row_strength = np.abs(grad_y).mean(axis=1)
    best_row = int(np.argmax(row_strength))
    return search_top + best_row


def profile_face_points(image: np.ndarray, box: tuple[int, int, int, int], facing: int) -> FacePoints:
    x, y, w, h = box
    chin_y = float(y + 1.08 * h)
    front_x = x + w * (0.7 if facing > 0 else 0.3)
    back_edge = x + w * (0.1 if facing > 0 else 0.9)
    front_edge = x + w * (0.9 if facing > 0 else 0.1)

    eye = detect_profile_eye(image, box, facing)
    eye_y = eye[1] if eye is not None else y + h * 0.44
    span = chin_y - eye_y
    cheek_y = eye_y + 0.4 * span

    neck_x = front_x - facing * 0.35 * w
    neck_bottom_y = find_neck_bottom(image, int(neck_x - 0.25 * w), y, int(0.5 * w), h, int(chin_y))

    points: FacePoints = {
        "neck_top": (float(neck_x), chin_y),
        "neck_bottom": (float(neck_x), float(neck_bottom_y)),
        "face_top": (float(front_x), float(eye_y - 0.75 * span)),
        "chin": (float(front_x), chin_y),
        "face_left": (float(min(back_edge, front_edge)), float(cheek_y)),
        "face_right": (float(max(back_edge, front_edge)), float(cheek_y)),
    }
    if eye is not None:
        points["right_eye" if facing > 0 else "left_eye"] = (float(eye[0]), float(eye[1]))
    return points


def detect_face_points(image: np.ndarray) -> FacePoints:
    box = detect_face_box(image)
    if box is None:
        profile = detect_profile_box(image)
        return profile_face_points(image, *profile) if profile is not None else {}
    x, y, w, h = box
    chin_y = int(round(y + h + CHIN_OFFSET * h))

    eyes = detect_eyes(image, box)
    mouth = detect_mouth(image, box)

    if mouth is not None:
        mid_x = mouth[0]
    elif len(eyes) == 2:
        mid_x = (eyes[0][0] + eyes[1][0]) / 2.0
    else:
        mid_x = x + w / 2.0

    down = np.array([0.0, 1.0])
    if len(eyes) == 2:
        eye_line = np.array(eyes[1]) - np.array(eyes[0])
        if eye_line[0] > 0:
            down = np.array([-eye_line[1], eye_line[0]]) / np.linalg.norm(eye_line)
    u_hat = np.array([down[1], -down[0]])

    if eyes:
        eye_y = float(np.mean([e[1] for e in eyes]))
    else:
        eye_y = y + h * 0.40
    origin = np.array([mouth[0], mouth[1]]) if mouth is not None else np.array([mid_x, eye_y])

    def on_axis(t: float) -> np.ndarray:
        return origin + down * t

    t_eye = float(np.dot(np.array([mid_x, eye_y]) - origin, down))
    if len(eyes) == 2:
        t_eye = float(np.dot((np.array(eyes[0]) + np.array(eyes[1])) / 2.0 - origin, down))
    t_chin = (chin_y - origin[1]) / down[1]
    span = t_chin - t_eye
    chin = on_axis(t_chin)
    top = on_axis(t_eye - 0.75 * span)
    cheek_level = on_axis(t_eye + 0.4 * span)

    box_cx = x + w / 2.0
    u_x = max(abs(u_hat[0]), 0.5)
    half_left = (cheek_level[0] - (box_cx - 0.4 * w)) / u_x
    half_right = ((box_cx + 0.4 * w) - cheek_level[0]) / u_x
    if len(eyes) == 2:
        eye_left, eye_right = (1.9 * abs(float(np.dot(np.array(e) - origin, u_hat))) for e in eyes)
        half_left, half_right = min(half_left, eye_left), min(half_right, eye_right)
    half_left, half_right = max(half_left, 0.15 * w), max(half_right, 0.15 * w)
    left = cheek_level - u_hat * half_left
    right = cheek_level + u_hat * half_right

    neck_bottom_y = find_neck_bottom(image, x, y, w, h, chin_y)

    def _pt(p) -> tuple[float, float]:
        return float(p[0]), float(p[1])

    points = {
        "neck_top": (float(mid_x), float(chin_y)),
        "neck_bottom": (float(mid_x), float(neck_bottom_y)),
        "face_top": _pt(top),
        "chin": _pt(chin),
        "face_left": _pt(left),
        "face_right": _pt(right),
    }
    if len(eyes) == 2:
        points["left_eye"], points["right_eye"] = _pt(eyes[0]), _pt(eyes[1])
    elif len(eyes) == 1:
        points["left_eye" if eyes[0][0] < mid_x else "right_eye"] = _pt(eyes[0])
    return points
