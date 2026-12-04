from effects.registry import POINT_LABELS


EFFECT_LABELS = {
    "gta6": "GTA VI 🌴",
    "squish": "SQUISHED FACE 😖",
    "frog": "FROG 🐸",
    "sassy": "SASSY FACE 😉",
}

SLIME_LABELS = {'radius': 'Brush size',
 'strength': 'Press depth',
 'frequency': 'Wobble speed (Hz)',
 'damping': 'Wobble settle time (s)'}

POINT_NAMES = {'face_top': 'Top of forehead (hairline)',
 'chin': 'Tip of the chin',
 'face_left': 'Left edge of the face (at cheekbone level)',
 'face_right': 'Right edge of the face (at cheekbone level)',
 'left_eye': 'Left pupil (on the left side of the image)',
 'right_eye': 'Right pupil (on the right side of the image)',
 'neck_top': 'Top of the neck (just below the chin)',
 'neck_bottom': 'Base of the neck (at shoulder level)',
 'mouth': 'Center of the mouth (where the lips meet)'}

PARAM_LABELS = {'line_strength': 'Ink line strength',
 'colour_boost': 'Color boost',
 'background': 'Background',
 'logo': 'Logo',
 'strength': 'Compression strength',
 'bulge': 'Vertical stretch',
 'anchor': 'Fixed position (−1 forehead, 1 chin)',
 'eye_scale': 'Eye enlargement',
 'eye_radius': 'Eye magnifier radius',
 'jaw_widen': 'Jaw widening (front view)',
 'cheek_scale': 'Cheek enlargement (side profile)',
 'jaw_length': 'Jaw length',
 'jaw_bottom': 'Width at the base of the jaw',
 'squint': 'Squint strength',
 'brow_lift': 'Eyebrow lift',
 'wink_side': 'Eye to squint'}

ERROR_LABELS = {"neck_bottom, neck_top'tan daha aşağıda olmalı": 'Place the base of the neck below the top of the neck.',
 "neck_bottom, neck_top + chin_buffer'dan daha aşağıda olmalı": 'Move the base of the neck farther below the top of '
                                                                'the neck.',
 'face_top ile chin birbirine çok yakın': 'The forehead and chin points are too close together.',
 'face_left / face_right yüzün orta hattına çok yakın': 'One or both face edges are too close to the centerline.',
 'chin göz hizasına çok yakın': 'The chin point is too close to eye level.',
 'left_eye ile right_eye birbirine çok yakın': 'The eye points are too close together.',
 'chin göz noktasına çok yakın': 'The chin and eye points are too close together.',
 'mouth noktası çeneye çok yakın': 'The mouth and chin points are too close together.'}

POINTS = {key: POINT_NAMES[key] for key in (*POINT_LABELS, 'mouth')}


def point_options(item):
    return " or ".join(POINTS[key] for key in item.split(" / "))


def effect_error(error, missing):
    if error in ERROR_LABELS:
        return ERROR_LABELS[error]
    if missing:
        return "Add the required points: " + "; ".join(map(point_options, missing)) + "."
    if error.startswith("wink_side "):
        return "Choose either the left or the right eye to squint."
    return "The effect could not be applied. Check the point positions and effect settings."
