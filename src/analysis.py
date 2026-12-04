import cv2
import numpy as np

from warp_core import apply_displacement
from effects import EffectResult


def displacement_magnitude(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    return np.sqrt(dx ** 2 + dy ** 2)


def displacement_heatmap(dx: np.ndarray, dy: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    mag = displacement_magnitude(dx, dy)
    max_val = mag.max()
    normalized = np.zeros_like(mag, dtype=np.uint8) if max_val < 1e-6 else (mag / max_val * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, colormap)


def draw_displacement_vectors(
    image: np.ndarray, dx: np.ndarray, dy: np.ndarray,
    step: int = 25, max_arrow_length: float = 20.0, color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    out = image.copy()
    h, w = dx.shape
    mag = displacement_magnitude(dx, dy)
    max_mag = mag.max()
    if max_mag < 1e-6:
        return out

    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            m = mag[y, x]
            if m < 1e-3:
                continue
            length = max_arrow_length * (m / max_mag)
            ux, uy = -dx[y, x] / m, -dy[y, x] / m
            end = (int(x + ux * length), int(y + uy * length))
            cv2.arrowedLine(out, (x, y), end, color, 1, tipLength=0.3)
    return out


def compare_interpolation_methods(image: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> dict[str, np.ndarray]:
    methods = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
    return {name: apply_displacement(image, dx, dy, interpolation=interp) for name, interp in methods.items()}


def interpolation_zoom(image: np.ndarray, dx: np.ndarray, dy: np.ndarray, size: int = 80, zoom: int = 3) -> dict[str, np.ndarray]:
    """Crop the three interpolation results around the largest movement and enlarge them without smoothing."""
    h, w = image.shape[:2]
    size = min(size, h, w)
    cy, cx = np.unravel_index(int(np.argmax(displacement_magnitude(dx, dy))), (h, w))
    top = int(np.clip(cy - size // 2, 0, h - size))
    left = int(np.clip(cx - size // 2, 0, w - size))
    return {
        name: cv2.resize(out[top:top + size, left:left + size], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        for name, out in compare_interpolation_methods(image, dx, dy).items()
    }


def summarize_effect(result: EffectResult) -> str:
    mag = displacement_magnitude(result.dx, result.dy)
    affected = result.mask if result.mask is not None else (mag > 1e-3).astype(np.float32)
    affected_pixels = affected > 0.05
    affected_fraction = float(affected_pixels.mean())
    mean_displacement = float(mag[affected_pixels].mean()) if affected_fraction > 0 else 0.0

    lines = [
        "Uygulanan DIP teknikleri:",
        *[f"  - {t}" for t in result.techniques],
        f"Maksimum deplasman: {mag.max():.1f} px",
        f"Etkilenen bölgede ortalama deplasman: {mean_displacement:.1f} px",
        f"Etkilenen alan: %{affected_fraction * 100:.1f}",
    ]
    return "\n".join(lines)
