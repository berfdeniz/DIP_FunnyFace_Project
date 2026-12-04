import cv2
import numpy as np

FRAME_WIDTH = 300
BORDER = 24
GAP = 16
PAPER = 244
LUMA = (0.114, 0.587, 0.299)
CLAHE_CLIP = 1.0
CLAHE_MIX = 0.5
VIGNETTE = 0.35
GRAIN = 6.0


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    b, g, r = (image[:, :, i].astype(np.float32) for i in range(3))
    gray = LUMA[0] * b + LUMA[1] * g + LUMA[2] * r
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def boost_contrast(gray: np.ndarray, clip: float = CLAHE_CLIP, mix: float = CLAHE_MIX) -> np.ndarray:
    equalized = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)
    blended = (1.0 - mix) * gray.astype(np.float32) + mix * equalized.astype(np.float32)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def vignette_mask(h: int, w: int, strength: float = VIGNETTE) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xs - (w - 1) / 2) / max((w - 1) / 2, 1)
    ny = (ys - (h - 1) / 2) / max((h - 1) / 2, 1)
    radius2 = (nx * nx + ny * ny) / 2.0
    return (1.0 - strength * radius2).astype(np.float32)


def add_grain(gray: np.ndarray, sigma: float = GRAIN, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0.0, sigma, gray.shape).astype(np.float32)
    return np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def booth_frame(image: np.ndarray, width: int = FRAME_WIDTH, seed: int = 0) -> np.ndarray:
    h, w = image.shape[:2]
    height = max(1, round(h * width / w))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    gray = boost_contrast(to_gray(resized))
    shaded = gray.astype(np.float32) * vignette_mask(height, width)
    return add_grain(np.clip(shaded, 0, 255).astype(np.uint8), seed=seed)


def make_strip(images: list[np.ndarray], width: int = FRAME_WIDTH) -> np.ndarray:
    if not images:
        raise ValueError("photobooth needs at least one image")
    frames = [booth_frame(image, width, seed=index) for index, image in enumerate(images)]
    height = 2 * BORDER + sum(f.shape[0] for f in frames) + GAP * (len(frames) - 1)
    strip = np.full((height, width + 2 * BORDER), PAPER, np.uint8)
    y = BORDER
    for frame in frames:
        strip[y:y + frame.shape[0], BORDER:BORDER + width] = frame
        y += frame.shape[0] + GAP
    return cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
