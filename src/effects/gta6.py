import hashlib
from pathlib import Path

import cv2
import numpy as np

from effects import EffectResult
from region_select import FacePoints, validate_points

REQUIRED_POINTS = ["chin", "face_left", "face_right"]
LOGO_PATH = Path(__file__).resolve().parents[2] / "assets" / "gta6_logo.png"

GRAY_LIMIT = 4.0
BILATERAL_PASSES = 4
POSTER_LEVELS = 7
SHADOW_TINT = (10.0, -22.0)
MID_TINT = (7.0, -2.0)
LIGHT_TINT = (14.0, 12.0)
SUNSET_TOP = (200.0, 90.0, 230.0)
SUNSET_BOTTOM = (90.0, 150.0, 255.0)
GRAY_PALETTE = [(0.0, (90, 30, 70)), (0.3, (170, 70, 170)), (0.55, (170, 130, 245)), (0.8, (120, 190, 255)),
                (1.0, (200, 240, 255))]
INK = (60.0, 20.0, 50.0)
SKY_STOPS = [(0.0, (205, 150, 120)), (0.45, (200, 140, 210)), (0.8, (170, 160, 245)), (1.0, (150, 200, 255))]
PALM = (90.0, 40.0, 75.0)
CITY = (175.0, 120.0, 175.0)
BACKGROUND_SEED = 7
LOGO_SHARE, LOGO_MARGIN = 0.22, 0.03

_mask_cache: dict = {}


def is_colour_photo(image: np.ndarray) -> bool:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.abs(lab[..., 1:] - 128).mean()) >= GRAY_LIMIT


def face_box(points: FacePoints):
    left, right = points["face_left"][0], points["face_right"][0]
    width = max(abs(right - left), 1.0)
    chin = np.array(points["chin"], dtype=np.float32)
    top = points["face_top"][1] if "face_top" in points else chin[1] - 1.4 * width
    return (left + right) / 2.0, top, chin, width


def eye_keep(shape, points: FacePoints) -> np.ndarray | None:
    eyes = [points[k] for k in ("left_eye", "right_eye") if k in points]
    if not eyes:
        return None
    if len(eyes) == 2:
        eye_dist = float(np.hypot(eyes[1][0] - eyes[0][0], eyes[1][1] - eyes[0][1]))
    else:
        eye_dist = 0.3 * abs(points["face_right"][0] - points["face_left"][0])
    keep = np.zeros(shape, dtype=np.float32)
    for x, y in eyes:
        cv2.ellipse(keep, (int(x), int(y)), (int(0.32 * eye_dist), int(0.2 * eye_dist)), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(keep, (0, 0), max(1.0, 0.08 * eye_dist))


def smooth_paint(image: np.ndarray) -> np.ndarray:
    smooth = image
    for _ in range(BILATERAL_PASSES):
        smooth = cv2.bilateralFilter(smooth, 9, 50, 9)
    return smooth


def soft_posterize(lightness: np.ndarray, levels: int) -> np.ndarray:
    base = np.floor(lightness * levels)
    frac = lightness * levels - base
    return (base + np.clip((frac - 0.72) / 0.28, 0.0, 1.0)) / levels


def grade_colour(image: np.ndarray, colour_boost: float, keep=None) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0] / 255.0
    posterized = 0.45 * soft_posterize(lightness, POSTER_LEVELS) + 0.55 * lightness
    lightness = posterized if keep is None else posterized * (1.0 - keep) + lightness * keep
    lightness = np.clip(lightness + 0.44 * (lightness - 0.5) * (1.0 - np.abs(2.0 * lightness - 1.0)), 0.0, 1.0)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    colour = np.clip(np.hypot(a, b) / 18.0, 0.0, 1.0)
    a, b = a * colour_boost, b * colour_boost
    shadow = np.clip(1.0 - lightness / 0.45, 0.0, 1.0) ** 1.5
    light = np.clip((lightness - 0.55) / 0.45, 0.0, 1.0)
    mid = 1.0 - shadow - light
    a = a + shadow * SHADOW_TINT[0] + (mid * MID_TINT[0] + light * LIGHT_TINT[0]) * colour
    b = b + shadow * SHADOW_TINT[1] + (mid * MID_TINT[1] + light * LIGHT_TINT[1]) * colour
    graded = np.dstack([lightness * 255.0, a + 128.0, b + 128.0])
    return cv2.cvtColor(np.clip(graded, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)


def gradient_map(lightness: np.ndarray) -> np.ndarray:
    stops = np.array([p for p, _ in GRAY_PALETTE])
    colours = np.array([c for _, c in GRAY_PALETTE], dtype=np.float32)
    return np.dstack([np.interp(lightness, stops, colours[:, ch]) for ch in range(3)]).astype(np.float32)


def grade_gray(smooth: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0] / 255.0
    lab[..., 0] = np.clip(0.6 * soft_posterize(lightness, 6) + 0.4 * lightness, 0, 1) * 255
    painted = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    lum = np.clip(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 * 1.1 + 0.05, 0, 1)
    return painted * 0.5 + gradient_map(lum) * 0.5


def sunset_light(h: int, w: int) -> np.ndarray:
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    return (1.0 - ys) * np.array(SUNSET_TOP, np.float32) + ys * np.array(SUNSET_BOTTOM, np.float32)


def screen(base: np.ndarray, light: np.ndarray, amount: float) -> np.ndarray:
    return 255.0 - (255.0 - base) * (255.0 - light * amount) / 255.0


def xdog(gray: np.ndarray, sigma=1.4, k=1.6, p=22.0, eps=0.38, phi=10.0) -> np.ndarray:
    fine = cv2.GaussianBlur(gray, (0, 0), sigma)
    coarse = cv2.GaussianBlur(gray, (0, 0), sigma * k)
    d = (1.0 + p) * fine - p * coarse
    return np.clip(np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps))), 0.0, 1.0)


def clean_lines(lines: np.ndarray, min_area: int) -> np.ndarray:
    ink = (lines < 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], lines, 1.0)


def ink_lines(smooth: np.ndarray, keep, strength: float) -> np.ndarray:
    h, w = smooth.shape[:2]
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lines = clean_lines(xdog(gray), max(12, int(0.00004 * h * w)))
    lines = cv2.GaussianBlur(lines, (0, 0), 0.6)
    if keep is not None:
        lines = lines * (1.0 - keep) + (1.0 - 0.2 * (1.0 - lines)) * keep
    return 1.0 - strength * (1.0 - lines)


def stylize(image: np.ndarray, points: FacePoints, line_strength: float, colour_boost: float) -> np.ndarray:
    h, w = image.shape[:2]
    keep = eye_keep(image.shape[:2], points)
    smooth = smooth_paint(image)
    light = sunset_light(h, w)
    if is_colour_photo(image):
        painted = grade_colour(smooth, colour_boost, keep)
        if keep is not None:
            detail = grade_colour(cv2.bilateralFilter(image, 5, 30, 5), colour_boost, np.ones_like(keep))
            painted = painted * (1.0 - keep[..., None]) + detail * keep[..., None]
        painted = screen(painted, light, 0.15)
    else:
        painted = screen(grade_gray(smooth), light, 0.35)
    lines = ink_lines(smooth, keep, line_strength)[..., None]
    out = painted * lines + np.array(INK, np.float32) * (1.0 - lines)
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    out = out * (1.0 - 0.12 * np.clip(vignette, 0.0, 1.5))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def person_mask(image: np.ndarray, points: FacePoints) -> np.ndarray:
    key = (hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest(), image.shape,
           tuple(sorted((k, tuple(map(float, v))) for k, v in points.items())))
    if key in _mask_cache:
        return _mask_cache[key]
    h, w = image.shape[:2]
    cx, top, chin, fw = face_box(points)
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    border = max(4, int(0.03 * w))
    side_stop = int(min(h, max(chin[1], 0)))
    mask[:border] = cv2.GC_BGD
    mask[:side_stop, :border] = cv2.GC_BGD
    mask[:side_stop, -border:] = cv2.GC_BGD
    head_centre = (int(cx), int((top + chin[1]) / 2 - 0.2 * fw))
    cv2.ellipse(mask, head_centre, (int(0.9 * fw), int(0.85 * (chin[1] - top))), 0, 0, 360, cv2.GC_PR_FGD, -1)
    shoulder_y = chin[1] + 1.3 * fw
    shoulders = np.array([[cx - 0.55 * fw, chin[1]], [cx + 0.55 * fw, chin[1]], [cx + 2.3 * fw, shoulder_y],
                          [cx + 2.3 * fw, h], [cx - 2.3 * fw, h], [cx - 2.3 * fw, shoulder_y]], np.int32)
    cv2.fillPoly(mask, [shoulders], cv2.GC_PR_FGD)
    torso = np.array([[cx - 0.4 * fw, chin[1] + 0.15 * fw], [cx + 0.4 * fw, chin[1] + 0.15 * fw],
                      [cx + 1.25 * fw, h], [cx - 1.25 * fw, h]], np.int32)
    cv2.fillPoly(mask, [torso], cv2.GC_FGD)
    core_centre = (int(cx), int((top + chin[1]) / 2 + 0.1 * fw))
    cv2.ellipse(mask, core_centre, (int(0.3 * fw), int(0.35 * (chin[1] - top))), 0, 0, 360, cv2.GC_FGD, -1)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(image, mask, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    found = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    head = np.zeros((h, w), np.uint8)
    cv2.ellipse(head, head_centre, (int(1.5 * fw), int(1.1 * (chin[1] - top))), 0, 0, 360, 1, -1)
    size = int(0.25 * fw) | 1
    ring = cv2.dilate(found, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) & head & (found == 0)
    mask[(ring > 0) & (mask == cv2.GC_PR_BGD)] = cv2.GC_PR_FGD
    cv2.grabCut(image, mask, None, bgd, fgd, 3, cv2.GC_EVAL)
    found = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    found = cv2.morphologyEx(found, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(found, 8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros(count, dtype=bool)
        keep[1:] = areas >= 0.08 * areas.max()
        found = keep[labels].astype(np.uint8)
    result = cv2.GaussianBlur(found.astype(np.float32), (0, 0), 1.5)
    _mask_cache.clear()
    _mask_cache[key] = result
    return result


def bezier(p0, p1, p2, p3, n=30):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def draw_palm(canvas, base, height, lean, rng):
    top = base + np.array([lean * height, -height])
    trunk = bezier(base, base + np.array([0, -0.4 * height]), top + np.array([-0.3 * lean * height, 0.3 * height]), top)
    for i in range(len(trunk) - 1):
        thick = int(max(2, height * (0.05 - 0.03 * i / len(trunk))))
        cv2.line(canvas, tuple(trunk[i].astype(int)), tuple(trunk[i + 1].astype(int)), 255, thick, cv2.LINE_AA)
    for angle in np.linspace(-170, -10, 9) + rng.uniform(-8, 8, 9):
        a = np.deg2rad(angle)
        length = height * rng.uniform(0.38, 0.55)
        tip = top + length * np.array([np.cos(a), np.sin(a) + 0.55])
        mid = top + 0.55 * length * np.array([np.cos(a), np.sin(a) - 0.1])
        spine = bezier(top, mid, (mid + tip) / 2 + np.array([0, -0.05 * length]), tip, 20)
        normal = np.array([-np.sin(a), np.cos(a)])
        widths = 0.11 * length * np.sin(np.linspace(0, np.pi, len(spine))) ** 0.7
        jag = 1 + 0.35 * (np.arange(len(spine)) % 2)
        left = spine + normal * (widths * jag)[:, None]
        right = spine - normal * (widths * jag)[:, None]
        cv2.fillPoly(canvas, [np.vstack([left, right[::-1]]).astype(np.int32)], 255, cv2.LINE_AA)


def sunset_background(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(BACKGROUND_SEED)
    horizon = int(0.7 * h)
    ys = np.linspace(0.0, 1.0, horizon)
    stops = np.array([p for p, _ in SKY_STOPS])
    colours = np.array([c for _, c in SKY_STOPS], dtype=np.float32)
    sky = np.stack([np.interp(ys, stops, colours[:, ch]) for ch in range(3)], -1)[:, None, :] * np.ones((1, w, 1))
    yy, xx = np.mgrid[0:horizon, 0:w]
    glow = np.exp(-(((xx - 0.62 * w) / (0.35 * w)) ** 2 + ((yy - horizon) / (0.25 * h)) ** 2))
    canvas = np.zeros((h, w, 3), np.float32)
    canvas[:horizon] = sky + glow[..., None] * np.array([40, 70, 60])
    sea_y = np.linspace(0.0, 1.0, h - horizon)[:, None]
    canvas[horizon:] = ((1 - sea_y) * np.array([200, 150, 200]) + sea_y * np.array([170, 110, 130]))[:, None, :]
    for y in range(horizon + 2, h, 6):
        x0 = int(rng.uniform(0, w))
        cv2.line(canvas, (x0, y), (x0 + int(rng.uniform(0.05, 0.25) * w), y), (235, 205, 240), 1, cv2.LINE_AA)
    city = np.zeros((h, w), np.uint8)
    x = 0
    while x < w:
        bw, bh = int(rng.uniform(0.02, 0.05) * w), int(rng.uniform(0.04, 0.17) * h)
        if rng.random() < 0.85:
            cv2.rectangle(city, (x, horizon - bh), (x + bw, horizon), 255, -1)
        x += bw + int(rng.uniform(0, 0.01) * w)
    city_alpha = cv2.GaussianBlur(city.astype(np.float32) / 255, (0, 0), 0.8)[..., None] * 0.55
    canvas = canvas * (1 - city_alpha) + np.array(CITY) * city_alpha
    palms = np.zeros((h, w), np.uint8)
    draw_palm(palms, np.array([0.08 * w, h * 1.02]), 0.8 * h, 0.18, rng)
    draw_palm(palms, np.array([0.93 * w, h * 1.02]), 0.7 * h, -0.2, rng)
    draw_palm(palms, np.array([0.8 * w, horizon + 0.02 * h]), 0.3 * h, -0.12, rng)
    palm_alpha = cv2.GaussianBlur(palms.astype(np.float32) / 255, (0, 0), 0.8)[..., None] * 0.9
    canvas = canvas * (1 - palm_alpha) + np.array(PALM) * palm_alpha
    return np.clip(canvas, 0, 255).astype(np.uint8)


def load_logo():
    if not LOGO_PATH.exists():
        return None
    return cv2.imread(str(LOGO_PATH), cv2.IMREAD_UNCHANGED)


def add_logo(image: np.ndarray, logo) -> np.ndarray:
    if logo is None or logo.ndim != 3 or logo.shape[2] != 4:
        return image
    h, w = image.shape[:2]
    lw = max(1, int(LOGO_SHARE * w))
    lh = max(1, int(logo.shape[0] * lw / logo.shape[1]))
    margin = int(LOGO_MARGIN * w)
    if lh + margin >= h or lw + margin >= w:
        return image
    small = cv2.resize(logo, (lw, lh), interpolation=cv2.INTER_AREA)
    alpha = cv2.GaussianBlur(small[..., 3].astype(np.float32) / 255.0, (0, 0), 0.6)[..., None]
    x0, y0 = w - lw - margin, h - lh - margin
    out = image.astype(np.float32)
    region = out[y0:y0 + lh, x0:x0 + lw]
    out[y0:y0 + lh, x0:x0 + lw] = region * (1 - alpha) + small[..., :3].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_gta6(
    image: np.ndarray,
    points: FacePoints,
    line_strength: float = 1.0,
    colour_boost: float = 1.35,
    background: str = "sunset",
    logo: str = "on",
) -> EffectResult:
    missing = validate_points(REQUIRED_POINTS, points)
    if missing:
        raise ValueError(f"GTA6 efekti için eksik nokta(lar): {missing}")
    if background not in ("sunset", "original") or logo not in ("on", "off"):
        raise ValueError("background 'sunset' ya da 'original', logo 'on' ya da 'off' olmalı")
    h, w = image.shape[:2]
    styled = stylize(image, points, float(np.clip(line_strength, 0.0, 1.0)), float(np.clip(colour_boost, 1.0, 2.0)))
    mask = np.ones((h, w), dtype=np.float32)
    if background == "sunset":
        mask = person_mask(image, points)
        alpha = mask[..., None]
        styled = np.clip(styled * alpha + sunset_background(h, w) * (1 - alpha), 0, 255).astype(np.uint8)
    if logo == "on":
        styled = add_logo(styled, load_logo())
    zero = np.zeros((h, w), dtype=np.float32)
    return EffectResult(
        output=styled,
        dx=zero,
        dy=zero.copy(),
        mask=mask,
        techniques=[
            "edge-preserving smoothing: bilateral filter (painted look)",
            "intensity transform: soft posterization and split toning in LAB (colour grade)",
            "edge detection: XDoG ink lines with connected-component cleanup",
            "segmentation + blending: GrabCut person mask, sunset background and logo alpha blending",
        ],
    )
