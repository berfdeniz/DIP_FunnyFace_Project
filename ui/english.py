from effects.registry import POINT_LABELS


EFFECT_LABELS = {'gta6': 'GTA6', 'squish': 'Squished Face', 'frog': 'Frog Eyes', 'sassy': 'Sassy Face'}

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
 'colour_boost': 'Colour boost',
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

TECHNIQUE_PHRASES = {'geometric transform': 'Geometric transform',
 'önden modu': 'front view',
 'profil modu': 'side profile',
 'dairesel radyal büyüteç (göz)': 'circular radial magnification (eye)',
 'yatay itme (çene genişletme)': 'horizontal displacement (jaw widening)',
 'dairesel büyüteç (yanak)': 'circular magnification (cheek)',
 'interpolation: bilinear': 'Interpolation: bilinear',
 'ters eşleme': 'inverse mapping',
 'masking:': 'Masking:',
 '(1-r²)² radyal ağırlık ve smoothstep pencereler (C1-sürekli geçiş)': '(1-r²)² radial weights and smoothstep windows '
                                                                       '(C1-continuous transition)',
 'Jacobian kontrolü: katlanma koruması (ölçek=': 'Jacobian check: foldover prevention (scale=',
 'bağımsız band remap bileşenleri (yüz saf öteleme / boyun uzatma / gövde kaydırma)': 'independent remapping bands '
                                                                                      '(face translation / neck '
                                                                                      'stretch / torso shift)',
 "düz-tepeli pencere + kontrollü dikey harmanlama (shear'sız, dikişsiz geçiş)": 'flat-top window and controlled '
                                                                                'vertical blending (seamless '
                                                                                'transition without shear)',
 'uzun düz çene (uzunluk': 'long, straight jaw (length',
 'taban ×': 'base width ×',
 'eliptik dikey sıkıştırma / öteleme': 'elliptical vertical compression and translation',
 'left göz kısık + öbür kaş kalkık': 'left eye squint and right eyebrow lift',
 'right göz kısık + öbür kaş kalkık': 'right eye squint and left eyebrow lift',
 'görünen göz kısık (kaş kaldırma yok: ikinci göz görünmüyor)': 'visible-eye squint only',
 'smoothstep pencereler ve (1-s²)² eliptik ağırlıklar (C1-sürekli geçiş)': 'smoothstep windows and (1-s²)² elliptical '
                                                                           'weights (C1-continuous transition)',
 'yüze bağlı eliptik koordinatlarda anizotropik ölçekleme (yatay sıkıştırma + alanı koruyan dikey uzama)': 'anisotropic '
                                                                                                           'scaling in '
                                                                                                           'face-aligned '
                                                                                                           'elliptical '
                                                                                                           'coordinates '
                                                                                                           '(horizontal '
                                                                                                           'compression '
                                                                                                           'and '
                                                                                                           'area-preserving '
                                                                                                           'vertical '
                                                                                                           'stretch)',
 'smoothstep radyal geçiş (C1-sürekli, sert sınır yok)': 'smoothstep radial transition (C1-continuous, soft edges)'}

SUMMARY_LABELS = {'Uygulanan DIP teknikleri': 'Image processing techniques',
 'Maksimum deplasman': 'Maximum displacement',
 'Etkilenen bölgede ortalama deplasman': 'Mean displacement in the affected area',
 'Etkilenen alan': 'Affected area'}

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


def analysis_text(summary):
    lines = []
    for line in summary.splitlines():
        heading, _, value = line.partition(":")
        if heading in SUMMARY_LABELS:
            value = value.strip()
            if value.startswith("%"):
                value = value[1:] + "%"
            lines.append(f"{SUMMARY_LABELS[heading]}: {value}".rstrip())
        elif line.startswith("  - "):
            translated = line
            for original, english in TECHNIQUE_PHRASES.items():
                translated = translated.replace(original, english)
            if all(char.isascii() or char in "²×" for char in translated):
                lines.append(translated)
            else:
                lines.append("  - Additional image processing technique")
    return "\n".join(lines)
