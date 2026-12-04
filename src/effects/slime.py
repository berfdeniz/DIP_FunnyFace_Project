import math
from dataclasses import dataclass

import numpy as np

from effects import EffectResult
from warp_core import apply_displacement

MAX_DEPTH = 0.6
HOLD_BASE = 0.35
HOLD_TAU = 0.4
DRAG_STEP = 0.2
SUPPORT = 4.0
WOBBLE_AMPLITUDE = 0.45
VISCOSITY = 0.12
SETTLE_LEVEL = 0.005
PRESS = 0
DRAG = 1


@dataclass(frozen=True)
class SlimeSettings:
    radius: float = 0.15
    strength: float = 0.7
    frequency: float = 2.5
    damping: float = 0.5


def brush_radius(h: int, w: int, radius: float) -> float:
    return max(2.0, radius * min(h, w))


def press_depth(strength: float, hold_time: float) -> float:
    grow = 1.0 - math.exp(-max(hold_time, 0.0) / HOLD_TAU)
    return float(np.clip(strength, 0.0, 1.0) * MAX_DEPTH * (HOLD_BASE + (1.0 - HOLD_BASE) * grow))


def wobble_factor(t: float | np.ndarray, frequency: float, damping: float) -> float | np.ndarray:
    t = np.maximum(t, 0.0)
    return -WOBBLE_AMPLITUDE * np.exp(-t / max(damping, 1e-6)) * np.sin(2.0 * np.pi * frequency * t)


def settle_time(damping: float) -> float:
    return float(-max(damping, 1e-6) * math.log(SETTLE_LEVEL))


def drag_substeps(start: tuple[float, float], end: tuple[float, float], radius: float):
    vx, vy = end[0] - start[0], end[1] - start[1]
    count = max(1, math.ceil(math.hypot(vx, vy) / (DRAG_STEP * radius)))
    previous = start
    for i in range(1, count + 1):
        point = (start[0] + vx * i / count, start[1] + vy * i / count)
        yield previous, point
        previous = point


class SlimeField:

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.dx = np.zeros((h, w), np.float32)
        self.dy = np.zeros((h, w), np.float32)

    def _brush(self, center: tuple[float, float], radius: float):
        sigma = max(radius / 2.0, 1e-6)
        reach = SUPPORT * sigma
        cx, cy = center
        x0, x1 = max(0, int(math.floor(cx - reach))), min(self.w, int(math.ceil(cx + reach)) + 1)
        y0, y1 = max(0, int(math.floor(cy - reach))), min(self.h, int(math.ceil(cy + reach)) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        rx, ry = xs - np.float32(cx), ys - np.float32(cy)
        dist2 = rx * rx + ry * ry
        weight = np.exp(-dist2 / np.float32(2 * sigma * sigma))
        weight[dist2 > reach * reach] = 0.0
        return (slice(y0, y1), slice(x0, x1)), xs, ys, rx, ry, weight

    def _sample(self, qx: np.ndarray, qy: np.ndarray):
        qx = np.clip(qx, 0, self.w - 1)
        qy = np.clip(qy, 0, self.h - 1)
        x0 = np.floor(qx).astype(np.int32)
        y0 = np.floor(qy).astype(np.int32)
        x1 = np.minimum(x0 + 1, self.w - 1)
        y1 = np.minimum(y0 + 1, self.h - 1)
        tx, ty = qx - x0, qy - y0

        def lerp(field):
            top = field[y0, x0] * (1 - tx) + field[y0, x1] * tx
            bottom = field[y1, x0] * (1 - tx) + field[y1, x1] * tx
            return top * (1 - ty) + bottom * ty

        return lerp(self.dx), lerp(self.dy)

    def _compose(self, brush, step_x: np.ndarray, step_y: np.ndarray):
        region, xs, ys = brush[0], brush[1], brush[2]
        old_x, old_y = self._sample(xs + step_x, ys + step_y)
        self.dx[region] = step_x + old_x
        self.dy[region] = step_y + old_y

    def press(self, center: tuple[float, float], radius: float, amount: float):
        brush = self._brush(center, radius)
        if brush is not None and amount:
            _, _, _, rx, ry, weight = brush
            self._compose(brush, amount * weight * rx, amount * weight * ry)

    def drag(self, start: tuple[float, float], end: tuple[float, float], radius: float):
        for a, b in drag_substeps(start, end, radius):
            brush = self._brush(b, radius)
            if brush is not None:
                weight = brush[5]
                self._compose(brush, -(b[0] - a[0]) * weight, -(b[1] - a[1]) * weight)

    def apply_stroke(self, stroke: dict):
        radius = float(stroke["radius"])
        for op in stroke["ops"]:
            if op[0] == PRESS:
                self.press((op[1], op[2]), radius, op[3])
            elif op[0] == DRAG:
                self.drag((op[1], op[2]), (op[3], op[4]), radius)


def apply_slime(image: np.ndarray, field: SlimeField) -> EffectResult:
    output = apply_displacement(image, field.dx, field.dy)
    return EffectResult(
        output=output,
        dx=field.dx.copy(),
        dy=field.dy.copy(),
        mask=None,
        techniques=[
            "Radial pinch displacement with a Gaussian brush (press)",
            "Forward warp translation along the drag path (drag)",
            "Composition of displacement fields with bilinear interpolation",
            "Backward mapping with bilinear interpolation (cv2.remap)",
        ],
    )
