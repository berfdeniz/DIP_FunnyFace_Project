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
from auto_detect import detect_face_points
from effects import run_effect_safely
from effects.registry import EFFECTS, missing_points
from english import EFFECT_LABELS, PARAM_LABELS, POINTS, analysis_text, effect_error, point_options
from io_utils import resize_to_working_resolution
from region_select import FacePoints, points_from_clicks


PAIRS = (("left_eye", "right_eye"), ("face_left", "face_right"))
PICKER = "landmark_picker"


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
        state.points = detect_face_points(state.image) if state.image is not None else {}
        state.point_messages = sort_point_pairs(state.points)
        state.preview_url = preview_url(state.image) if state.image is not None else None
        state.pop("point_target", None)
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
            .marker {
                position: absolute; transform: translate(-50%, -50%); display: grid;
                pointer-events: auto;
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
                {"x": x, "y": y, "number": number, "label": POINTS[key]}
                for number, key, (x, y) in marked
            ],
        },
        on_point_change=store_point,
    )
    if marked:
        with st.expander("Landmark labels", expanded=True):
            for number, key, (x, y) in marked:
                st.text(f"{number}. {POINTS[key]} · ({x:.0f}, {y:.0f})")


def point_controls(spec, points: FacePoints):
    missing = missing_points(spec, points)
    if missing:
        st.info("Missing points: " + "; ".join(map(point_options, missing)))
    selected = st.selectbox(
        "Point to add or edit",
        (None, *POINTS),
        format_func=lambda key: POINTS[key] if key else "Select missing points in order",
        key="point_target",
    )
    if selected in points and st.button("Remove selected point"):
        del points[selected]
        st.rerun()
    target = selected or (missing[0].split(" / ")[0] if missing else None)
    if target:
        st.caption(f"Click the Before image to mark: {POINTS[target]}")
    st.caption("For a side profile, mark the visible eye only. Left and right refer to the sides of the image.")
    return target


def effect_params(spec):
    saved = st.session_state.setdefault("effect_params", {})
    values = saved.setdefault(spec.key, spec.defaults())
    for param in spec.params:
        key = f"param_{spec.key}_{param.name}"
        if key not in st.session_state:
            st.session_state[key] = values[param.name]
        if param.kind == "float":
            values[param.name] = st.slider(
                PARAM_LABELS[param.name], min_value=param.min, max_value=param.max, step=param.step, key=key
            )
        elif param.kind == "choice":
            values[param.name] = st.selectbox(
                PARAM_LABELS[param.name], param.choices, format_func=str.capitalize, key=key
            )
    return values


def show_analysis(image, result):
    st.subheader("Displacement")
    heatmap, vectors = st.columns(2)
    heatmap.image(rgb(analysis.displacement_heatmap(result.dx, result.dy)), caption="Displacement heatmap")
    vectors.image(rgb(analysis.draw_displacement_vectors(image, result.dx, result.dy)), caption="Displacement vectors")
    st.subheader("Interpolation comparison")
    methods = analysis.compare_interpolation_methods(image, result.dx, result.dy)
    for column, (label, comparison) in zip(st.columns(len(methods)), methods.items()):
        column.image(rgb(comparison), caption=label.capitalize())
    st.subheader("Summary")
    st.text(analysis_text(analysis.summarize_effect(result)))


def show_contest(image, points, selected, selected_result):
    entries = list(EFFECTS.items())
    saved = st.session_state.effect_params
    for offset in range(0, len(entries), 2):
        for column, (key, spec) in zip(st.columns(2), entries[offset:offset + 2]):
            with column:
                st.subheader(EFFECT_LABELS[key])
                result, error = selected_result if key == selected else run_effect_safely(
                    spec.fn, image, points, **saved.get(key, spec.defaults())
                )
                if error is not None:
                    st.warning(effect_error(error, missing_points(spec, points)))
                if result is not None:
                    st.image(rgb(result.output), width="stretch")


def main():
    st.set_page_config(page_title="Funny Face", layout="wide")
    st.title("Funny Face")
    with st.sidebar:
        upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        st.session_state.pop("upload_id", None)
        st.info("Upload a face photo to get started.")
        return
    image = load_image(upload)
    if image is None:
        st.error("Could not open the image. Upload a valid JPEG, PNG, or WebP file.")
        return
    points = st.session_state.points

    with st.sidebar:
        selected = st.selectbox("Effect", tuple(EFFECTS), format_func=lambda key: EFFECT_LABELS[key])
        spec = EFFECTS[selected]
        st.subheader("Facial landmarks")
        target = point_controls(spec, points)
        st.subheader("Effect settings")
        params = effect_params(spec)

    for message in st.session_state.point_messages:
        st.info(message)
    result, error = run_effect_safely(spec.fn, image, points, **params)

    before, after = st.columns(2)
    with before:
        st.subheader("Before")
        pick_point(image, points, target)
    with after:
        st.subheader("After")
        if error is not None:
            st.warning(effect_error(error, missing_points(spec, points)))
        if result is not None:
            st.image(rgb(result.output), width="stretch")
            ok, png = cv2.imencode(".png", result.output)
            if ok:
                st.download_button(
                    "Download PNG", png.tobytes(), f"{selected}.png", "image/png", on_click="ignore"
                )
            else:
                st.error("Could not encode the result as PNG.")

    contest, technical = st.tabs(
        ("Competition Mode", "Technical Analysis"), key="results_tab", on_change="rerun"
    )
    if contest.open:
        with contest:
            st.caption("All effects use the same landmarks. Each effect uses its current settings.")
            show_contest(image, points, selected, (result, error))
    if technical.open:
        with technical:
            if result is None:
                st.info("Apply an effect successfully to see its technical analysis.")
            else:
                show_analysis(image, result)


if __name__ == "__main__":
    main()
