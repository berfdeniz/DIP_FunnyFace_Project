import sys
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analysis
import photobooth
from auto_detect import detect_face_points
from effects import run_effect_safely
from effects import slime
from effects.registry import EFFECTS, missing_points
from english import EFFECT_LABELS, PARAM_LABELS, POINTS, SLIME_LABELS, effect_error
from io_utils import resize_to_working_resolution
from region_select import FacePoints, points_from_clicks


PAIRS = (("left_eye", "right_eye"), ("face_left", "face_right"))
PICKER = "landmark_picker"
SLIME = "slime_canvas"
SLIME_SLIDERS = (
    ("radius", 0.05, 0.35, 0.01),
    ("strength", 0.0, 1.0, 0.05),
    ("frequency", 1.0, 6.0, 0.25),
    ("damping", 0.1, 1.5, 0.05),
)


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preview_url(image):
    buffer = BytesIO()
    Image.fromarray(rgb(image)).save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def sort_point_pairs(points: FacePoints) -> list[str]:
    messages = []
    for left, right in PAIRS:
        if left in points and right in points and points[left][0] > points[right][0]:
            points[left], points[right] = points[right], points[left]
            messages.append(f"Swapped “{POINTS[left]}” and “{POINTS[right]}” to match their positions in the image.")
    return messages


def load_image(upload):
    state = st.session_state
    if state.get("upload_id") != upload.file_id:
        data = np.frombuffer(upload.getbuffer(), dtype=np.uint8)
        try:
            decoded = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except cv2.error:
            decoded = None
        state.upload_id = upload.file_id
        state.image = resize_to_working_resolution(decoded) if decoded is not None else None
        state.auto_points = detect_face_points(state.image) if state.image is not None else {}
        state.point_messages = sort_point_pairs(state.auto_points)
        state.points = state.auto_points.copy()
        state.preview_url = preview_url(state.image) if state.image is not None else None
    return state.image


def store_point():
    state = st.session_state
    event = state[PICKER].get("point")
    if not event or event["upload"] != state.get("upload_id") or event["key"] not in POINTS:
        return
    height, width = state.image.shape[:2]
    x = min(width - 1, max(0, event["x"]))
    y = min(height - 1, max(0, event["y"]))
    state.points.update(points_from_clicks([event["key"]], [(x, y)]))
    state.point_messages = sort_point_pairs(state.points)


def pick_point(image, points: FacePoints, target):
    picker = st.components.v2.component(
        "funny_face_point_picker",
        html='<div class="point-picker"><img alt="Source photo for selecting facial landmarks" '
             'draggable="false"><div class="markers"></div></div>',
        css="""
            .point-picker { position: relative; width: 100%; overflow: hidden; }
            .point-picker[data-active="true"] { cursor: crosshair; }
            img { position: absolute; display: block; width: 100%; height: 100%; }
            .markers { position: absolute; inset: 0; pointer-events: none; }
            .marker:active { cursor: grabbing; }
            .marker {
                position: absolute; transform: translate(-50%, -50%); display: grid;
                pointer-events: auto; cursor: grab; touch-action: none; user-select: none;
                place-items: center; min-width: 1.35rem; height: 1.35rem; border-radius: 50%;
                background: rgb(255, 215, 112); color: rgb(28, 24, 17);
                border: 1px solid rgb(28, 24, 17); font-size: .75rem; font-weight: 700;
            }
        """,
        js=Path(__file__).with_name("point_picker.js").read_text(encoding="utf-8"),
    )
    height, width = image.shape[:2]
    marked = [(number, key, points[key]) for number, key in enumerate(POINTS, 1) if key in points]
    picker(
        key=PICKER,
        data={
            "image": st.session_state.preview_url,
            "upload": st.session_state.upload_id,
            "width": width,
            "height": height,
            "target": target,
            "points": [
                {"key": key, "x": x, "y": y, "number": number, "label": POINTS[key]}
                for number, key, (x, y) in marked
            ],
        },
        on_point_change=store_point,
    )


def reset_manual_edits():
    state = st.session_state
    state.points = state.auto_points.copy()
    state.point_messages = []
    state.pop("effect_params", None)
    for spec in EFFECTS.values():
        for param in spec.params:
            state.pop(f"param_{spec.key}_{param.name}", None)


def effect_params(spec):
    saved = st.session_state.setdefault("effect_params", {})
    values = saved.setdefault(spec.key, spec.defaults())
    for param in spec.params:
        key = f"param_{spec.key}_{param.name}"
        if key not in st.session_state:
            st.session_state[key] = values[param.name]
        if param.kind == "float":
            values[param.name] = st.slider(
                PARAM_LABELS.get(param.name, param.label), min_value=param.min, max_value=param.max, step=param.step, key=key
            )
        elif param.kind == "choice":
            values[param.name] = st.selectbox(
                PARAM_LABELS.get(param.name, param.label), param.choices, format_func=str.capitalize, key=key
            )
    return values


def show_analysis(image, result):
    st.subheader("Displacement")
    heatmap, vectors = st.columns(2)
    heatmap.image(rgb(analysis.displacement_heatmap(result.dx, result.dy)), caption="Displacement heatmap")
    vectors.image(rgb(analysis.draw_displacement_vectors(image, result.dx, result.dy)), caption="Displacement vectors")
    st.subheader("Interpolation")
    st.caption("The same effect sampled with three methods, zoomed in where the pixels moved most.")
    for column, (name, crop) in zip(st.columns(3), analysis.interpolation_zoom(image, result.dx, result.dy).items()):
        column.image(rgb(crop), caption=name.capitalize(), width="stretch")
    st.subheader("Summary")
    movement = analysis.displacement_magnitude(result.dx, result.dy)
    farthest = float(movement.max())
    if farthest < 0.5:
        st.write("The picture stayed almost the same.")
        return

    changed = float((movement >= 0.5).mean()) * 100
    area = "less than 1%" if changed < 1 else f"about {changed:.0f}%"
    mean = float(movement[movement >= 0.5].mean())
    st.write(
        f"The effect shifted {area} of the picture. "
        f"The biggest shift was {farthest:.1f} pixels, and moved pixels shifted {mean:.1f} pixels on average."
    )


def slime_settings():
    defaults = slime.SlimeSettings()
    values = {}
    for name, low, high, step in SLIME_SLIDERS:
        values[name] = st.slider(
            SLIME_LABELS[name], min_value=low, max_value=high, value=getattr(defaults, name), step=step,
            key=f"slime_{name}",
        )
    return slime.SlimeSettings(**values)


def start_over():
    st.session_state.slime_reset = st.session_state.get("slime_reset", 0) + 1
    st.session_state.pop("slime_cache", None)


def slime_canvas(image, settings):
    canvas = st.components.v2.component(
        "funny_face_slime",
        html='<div class="slime"><canvas aria-label="Photo you can press and drag like slime"></canvas>'
             '<p class="fallback" hidden>Slime mode needs WebGL 2, which this browser does not provide.</p></div>',
        css="""
            .slime { position: relative; width: 100%; }
            canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
            canvas:active { cursor: grabbing; }
            .fallback { position: absolute; inset: 0; display: grid; place-items: center; margin: 0; }
            .fallback[hidden] { display: none; }
        """,
        js=Path(__file__).with_name("slime.js").read_text(encoding="utf-8"),
    )
    height, width = image.shape[:2]
    result = canvas(
        key=SLIME,
        data={
            "image": st.session_state.preview_url,
            "upload": st.session_state.upload_id,
            "reset": st.session_state.get("slime_reset", 0),
            "width": width,
            "height": height,
            "radius": slime.brush_radius(height, width, settings.radius),
            "strength": settings.strength,
            "max_depth": slime.MAX_DEPTH,
            "hold_base": slime.HOLD_BASE,
            "hold_tau": slime.HOLD_TAU,
            "drag_step": slime.DRAG_STEP,
            "viscosity": slime.VISCOSITY,
            "frequency": settings.frequency,
            "damping": settings.damping,
            "settle": slime.settle_time(settings.damping),
            "wobble_amplitude": slime.WOBBLE_AMPLITUDE,
        },
        on_strokes_change=lambda: None,
    )
    return result.strokes


def slime_field(image, sent):
    state = st.session_state
    key = (state.upload_id, state.get("slime_reset", 0))
    cache = state.get("slime_cache")
    if cache is None or cache["key"] != key:
        cache = state.slime_cache = {"key": key, "count": 0, "field": slime.SlimeField(*image.shape[:2])}
    if not sent or sent.get("upload") != key[0] or sent.get("reset") != key[1]:
        return cache["field"], cache["count"]
    strokes = sent.get("strokes", [])
    if len(strokes) < cache["count"]:
        cache.update(count=0, field=slime.SlimeField(*image.shape[:2]))
    for stroke in strokes[cache["count"]:]:
        cache["field"].apply_stroke(stroke)
    cache["count"] = len(strokes)
    return cache["field"], cache["count"]


def show_slime(image, settings):
    stage, _ = st.columns((3, 2))
    with stage:
        st.subheader("Squish me")
        sent = slime_canvas(image, settings)
        st.caption("Press and hold to push the photo in, drag to stretch it. Keep kneading as long as you like.")
        field, strokes = slime_field(image, sent)
        result = slime.apply_slime(image, field)
        restart, download = st.columns(2)
        restart.button("Start over", on_click=start_over, disabled=not strokes, width="stretch")
        ok, png = cv2.imencode(".png", result.output)
        if ok:
            download.download_button(
                "Download PNG", png.tobytes(), "slime.png", "image/png", on_click="ignore",
                disabled=not strokes, width="stretch",
            )
        else:
            download.error("Could not encode the result as PNG.")
    if st.toggle("Show technical analysis", key="slime_analysis"):
        st.subheader("Wobble after release")
        t = np.linspace(0.0, slime.settle_time(settings.damping), 200)
        st.line_chart(
            {"Seconds after release": t, "Wobble k(t)": slime.wobble_factor(t, settings.frequency, settings.damping)},
            x="Seconds after release", y="Wobble k(t)", height=220,
        )
        st.caption("D(t) = D_after + (D_after − D_before) · k(t), k(t) = −A · e^(−t/τ) · sin(2πft): "
                   "the last stroke snaps back a little, overshoots, and settles on the new shape.")
        if strokes:
            show_analysis(image, result)


def slime_toggle():
    return st.toggle("Slime mode", key="slime_mode", help="Press and drag the photo like slime.")


def photobooth_frames(image):
    state = st.session_state
    points = state.points
    saved = state.get("effect_params", {})
    frames, skipped = [], []
    for key, spec in EFFECTS.items():
        result, error = run_effect_safely(spec.fn, image, points, **saved.get(key, spec.defaults()))
        if result is None:
            label = EFFECT_LABELS.get(key, spec.label)
            skipped.append(f"{label} skipped: {effect_error(error, missing_points(spec, points))}")
        else:
            frames.append(result.output)
    cache = state.get("slime_cache")
    if cache and cache["count"] and cache["key"][0] == state.upload_id:
        frames.append(slime.apply_slime(image, cache["field"]).output)
    return frames, skipped


def toggle_photobooth():
    st.session_state.photobooth_open = not st.session_state.get("photobooth_open", False)


def photobooth_button():
    opened = st.session_state.get("photobooth_open", False)
    if not opened:
        image = b64encode(Path(__file__).with_name("photobooth-icon.png").read_bytes()).decode("ascii")
        st.html(f"""
            <style>
                .st-key-photobooth_button button {{
                    background-color: rgb(15, 118, 110);
                    border-color: rgb(15, 118, 110);
                    color: white;
                    display: inline-flex;
                    align-items: center;
                    justify-content: center;
                    gap: 0.3rem;
                }}
                .st-key-photobooth_button button [data-testid="stMarkdownContainer"] {{
                    flex: 0 1 auto;
                    width: auto;
                }}
                .st-key-photobooth_button button p {{
                    font-size: 1.125rem;
                    font-weight: 800;
                }}
                .st-key-photobooth_button button::before {{
                    content: "";
                    flex: 0 0 2rem;
                    height: 2rem;
                    background: center / 190% auto no-repeat url("data:image/png;base64,{image}");
                }}
                .st-key-photobooth_button button:hover {{
                    background-color: rgb(17, 94, 89);
                    border-color: rgb(17, 94, 89);
                    color: white;
                }}
            </style>
        """)
    st.button(
        "Back to editing" if opened else "PHOTOBOOTH",
        key="photobooth_button",
        icon=":material/arrow_back:" if opened else None,
        on_click=toggle_photobooth,
        width="stretch",
    )


PRINT_SECONDS = 3.6
PRINT_BURSTS = 8
PRINT_MOVE_SHARE = 0.6


def print_keyframes():
    frames = ["0% { transform: translateY(-100%); }"]
    span = 100 / PRINT_BURSTS
    for burst in range(1, PRINT_BURSTS + 1):
        offset = -100 + 100 * burst / PRINT_BURSTS
        moved = (burst - 1) * span + span * PRINT_MOVE_SHARE
        frames.append(f"{moved:.2f}% {{ transform: translateY({offset:.2f}%); }}")
        frames.append(f"{burst * span:.2f}% {{ transform: translateY({offset:.2f}%); }}")
    return "@keyframes booth-print { " + " ".join(frames) + " }"


def print_strip_html(png):
    source = b64encode(png).decode("ascii")
    return f"""
        <style>
            .booth {{ position: relative; display: inline-block; max-width: 100%; padding-top: 12px; }}
            .booth-slot {{
                position: absolute; top: 0; left: 0; right: 0; height: 24px; z-index: 1; border-radius: 6px;
                background:
                    repeating-linear-gradient(90deg, rgba(255, 255, 255, .045) 0 1px, rgba(0, 0, 0, .06) 1px 3px),
                    linear-gradient(#4a4c4f, #1e1f21 35%, #08090a 55%, #17181a 75%, #34363a);
                border: 1px solid #000;
                box-shadow: 0 2px 5px rgba(0, 0, 0, .45), inset 0 1px 0 rgba(255, 255, 255, .25);
                animation: booth-slot-fade .6s ease-out {PRINT_SECONDS + 0.3:.1f}s forwards;
            }}
            .booth-slot::before {{
                content: ""; position: absolute; top: 50%; left: 10px; right: 10px; height: 6px;
                transform: translateY(-50%); border-radius: 3px; background: #000;
                box-shadow: inset 0 2px 3px rgba(0, 0, 0, 1), 0 1px 0 rgba(255, 255, 255, .22),
                    0 -1px 0 rgba(0, 0, 0, .8);
            }}
            .booth-window {{ position: relative; z-index: 2; overflow: hidden; padding: 0 14px 20px; }}
            .booth-strip {{
                display: block; height: calc(100vh - 15rem); max-width: 100%; width: auto; object-fit: contain;
                box-shadow: 0 6px 18px rgba(0, 0, 0, .25);
                animation: booth-print {PRINT_SECONDS}s ease-in-out both;
            }}
            {print_keyframes()}
            @keyframes booth-slot-fade {{ to {{ opacity: 0; visibility: hidden; }} }}
            @media (prefers-reduced-motion: reduce) {{
                .booth-strip {{ animation: none; }}
                .booth-slot {{ display: none; }}
            }}
        </style>
        <div class="booth">
            <div class="booth-slot"></div>
            <div class="booth-window">
                <img class="booth-strip" alt="Black-and-white photo booth strip of every effect"
                     src="data:image/png;base64,{source}">
            </div>
        </div>
    """


def show_photobooth(image):
    frames, skipped = photobooth_frames(image)
    if not frames:
        for message in skipped:
            st.warning(message)
        st.info("No effect could run on this photo. Check the facial landmarks, then try again.")
        st.button("Back to editing", key="photobooth_back", on_click=toggle_photobooth)
        return
    strip = photobooth.make_strip(frames)
    ok, png = cv2.imencode(".png", strip)
    if not ok:
        st.error("Could not encode the strip as PNG.")
        return
    print_area, side = st.columns((1, 2))
    with print_area:
        st.html(print_strip_html(png.tobytes()))
    with side:
        st.subheader("Photobooth")
        st.caption("Every effect with its current settings, printed like a photo booth strip.")
        for message in skipped:
            st.warning(message)
        st.download_button(
            "Download", png.tobytes(), "photobooth.png", "image/png", on_click="ignore", width="stretch"
        )
        st.button("Back to editing", key="photobooth_back", on_click=toggle_photobooth, width="stretch")


def main():
    st.set_page_config(page_title="Funny Face", layout="wide")
    st.title("Funny Face")
    with st.sidebar:
        st.html("""
            <style>
                .st-key-photo_upload button[aria-label="Add files"] {
                    width: auto;
                    padding-inline: 0.5rem;
                    white-space: nowrap;
                }
                .st-key-photo_upload button[aria-label="Add files"] > * {
                    display: none;
                }
                .st-key-photo_upload button[aria-label="Add files"]::after {
                    content: "New image";
                }
            </style>
        """)
        upload = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp"], key="photo_upload"
        )
    if upload is None:
        st.session_state.pop("upload_id", None)
        st.info("Upload a face photo to get started.")
        return
    image = load_image(upload)
    if image is None:
        st.error("Could not open the image. Upload a valid JPEG, PNG, or WebP file.")
        return
    with st.sidebar:
        photobooth_button()
        slime_mode = slime_toggle()
        if slime_mode:
            st.subheader("Slime settings")
            settings = slime_settings()
    if st.session_state.get("photobooth_open"):
        show_photobooth(image)
        return
    if slime_mode:
        show_slime(image, settings)
        return

    with st.sidebar:
        selected = st.selectbox(
            "Effect", tuple(EFFECTS), format_func=lambda key: EFFECT_LABELS.get(key, EFFECTS[key].label)
        )
        spec = EFFECTS[selected]
        mode = st.radio("Application mode", ("Automatic", "Manual"), horizontal=True)
        manual = mode == "Manual"
        if manual:
            st.button(
                "Reset manual edits",
                on_click=reset_manual_edits,
                help="Restore the detected points and recommended settings for all effects.",
            )
            st.subheader("Effect settings")
            params = effect_params(spec)
        else:
            st.caption("Uses detected points and recommended settings.")
            params = spec.defaults()

    edit_points = manual and selected != "gta6"
    points = st.session_state.points if edit_points else st.session_state.auto_points
    missing = missing_points(spec, points)
    if edit_points:
        for message in st.session_state.point_messages:
            st.info(message)
    result, error = run_effect_safely(spec.fn, image, points, **params)

    before, after = st.columns(2)
    with before:
        st.subheader("Before")
        if edit_points:
            target = missing[0].split(" / ")[0] if missing else None
            pick_point(image, points, target)
            if target:
                st.caption(f"Click the photo to add: {POINTS[target]}.")
            st.caption("Drag a numbered point to adjust the effect. Hover over a number to see its label.")
        else:
            st.image(rgb(image), width="stretch")
    with after:
        st.subheader("After")
        if error is not None:
            if selected == "gta6" and missing:
                st.warning("GTA VI could not locate the face. Try a photo where the face is clearly visible.")
            else:
                st.warning(effect_error(error, missing))
                if not manual and selected != "gta6":
                    st.caption("Switch to Manual to add or adjust points.")
        if result is not None:
            st.image(rgb(result.output), width="stretch")
            ok, png = cv2.imencode(".png", result.output)
            if ok:
                st.download_button(
                    "Download PNG", png.tobytes(), f"{selected}.png", "image/png", on_click="ignore"
                )
            else:
                st.error("Could not encode the result as PNG.")

    technical = st.expander("Technical Analysis", key="technical_analysis", on_change="rerun")
    if technical.open:
        with technical:
            if result is None:
                st.info("Apply an effect successfully to see its technical analysis.")
            else:
                if selected == "gta6":
                    st.info("GTA VI changes colors, outlines, and the background without moving facial features.")
                else:
                    show_analysis(image, result)


if __name__ == "__main__":
    main()
