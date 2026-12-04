from dataclasses import dataclass, field
from typing import Callable

from effects import EffectResult
from effects.frog import apply_frog
from effects.gta6 import apply_gta6
from effects.sassy import apply_sassy
from effects.squish import apply_squish


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str
    default: float | int | str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class EffectSpec:
    key: str
    label: str
    fn: Callable[..., EffectResult]
    required_points: tuple[str, ...]
    any_of_points: tuple[str, ...] = ()
    params: tuple[Param, ...] = field(default_factory=tuple)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}


POINT_LABELS = {
    "face_top": "Yüzün üstü (alın / saç çizgisi)",
    "chin": "Çene ucu",
    "face_left": "Yüzün sol kenarı (elmacık hizası)",
    "face_right": "Yüzün sağ kenarı (elmacık hizası)",
    "left_eye": "Sol göz merkezi (görüntüde soldaki)",
    "right_eye": "Sağ göz merkezi (görüntüde sağdaki)",
    "neck_top": "Boynun üstü (çenenin hemen altı)",
    "neck_bottom": "Boynun altı (omuz hizası)",
}


EFFECTS: dict[str, EffectSpec] = {
    "gta6": EffectSpec(
        key="gta6",
        label="GTA6",
        fn=apply_gta6,
        required_points=("chin", "face_left", "face_right"),
        params=(
            Param("line_strength", "Çizgi kalınlığı", "float", 1.0, 0.0, 1.0, 0.05),
            Param("colour_boost", "Renk canlılığı", "float", 1.35, 1.0, 2.0, 0.05),
            Param("background", "Arka plan", "choice", "sunset", choices=("sunset", "original")),
            Param("logo", "Logo", "choice", "on", choices=("on", "off")),
        ),
    ),
    "squish": EffectSpec(
        key="squish",
        label="Sıkışmış Yüz",
        fn=apply_squish,
        required_points=("face_top", "chin", "face_left", "face_right"),
        params=(
            Param("strength", "Sıkıştırma miktarı", "float", 0.35, 0.0, 0.5, 0.01),
            Param("bulge", "Dikey uzama", "float", 1.0, 0.0, 1.0, 0.05),
            Param("anchor", "Sabit kalan hat (-1 alın, 1 çene)", "float", -0.4, -1.0, 1.0, 0.05),
        ),
    ),
    "frog": EffectSpec(
        key="frog",
        label="Kurbağa",
        fn=apply_frog,
        required_points=("chin", "face_left", "face_right"),
        any_of_points=("left_eye", "right_eye"),
        params=(
            Param("eye_scale", "Göz büyütme", "float", 0.45, 0.0, 0.9, 0.01),
            Param("eye_radius", "Göz büyüteci yarıçapı", "float", 0.42, 0.2, 0.7, 0.01),
            Param("jaw_widen", "Çene genişletme (önden)", "float", 0.25, 0.0, 0.3, 0.01),
            Param("cheek_scale", "Yanak büyütme (profil)", "float", 0.55, 0.0, 0.9, 0.01),
        ),
    ),
    "sassy": EffectSpec(
        key="sassy",
        label="Cilveli Yüz",
        fn=apply_sassy,
        required_points=("chin", "face_left", "face_right"),
        any_of_points=("left_eye", "right_eye"),
        params=(
            Param("jaw_length", "Çene uzunluğu", "float", 1.8, 1.0, 2.2, 0.05),
            Param("jaw_bottom", "Çene tabanı genişliği", "float", 0.55, 0.3, 1.0, 0.05),
            Param("squint", "Göz kısma", "float", 0.45, 0.0, 0.55, 0.01),
            Param("brow_lift", "Kaş kaldırma", "float", 0.10, 0.0, 0.19, 0.01),
            Param("wink_side", "Kısılan göz", "choice", "left", choices=("left", "right")),
        ),
    ),
}


def missing_points(spec: EffectSpec, points: dict) -> list[str]:
    missing = [key for key in spec.required_points if key not in points]
    if spec.any_of_points and not any(key in points for key in spec.any_of_points):
        missing.append(" / ".join(spec.any_of_points))
    return missing
