# UI Integration Guide

The image processing core in `src/` is independent of the UI framework. The Streamlit interface lives in `ui/`.

## Setup

Run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run ui/app.py
```

Declare UI libraries in `requirements.txt`. The point picker uses Streamlit's built-in component API.

## Integration flow

1. Add `src/` to Python's import path. The UI inserts the repository's `src/` directory into `sys.path`, and pytest uses `pytest.ini`.
2. Decode the uploaded image as BGR. Apply `io_utils.resize_to_working_resolution` before displaying it. Its longest side must be at most 800 pixels.
3. Run `auto_detect.detect_face_points` once per upload. Keep one shared `region_select.FacePoints` dictionary across effect and parameter changes.
4. Select an effect from `effects.registry.EFFECTS` and ask for missing points using `missing_points` and `POINT_LABELS`. Display detected points with labels and let users replace or remove them. Use `region_select.points_from_clicks` to convert selections into point entries.
5. Use `(x, y)` coordinates with the origin at the top left and y increasing downward. Map clicks from the displayed image to the working image's pixel coordinates.
6. Build float sliders from each parameter's `min`, `max`, `step`, and default. Build choice controls from `choices` and the default. Read these values from `spec.params`.
7. Call `effects.run_effect_safely(spec.fn, image, points, **params)` and display the returned error when applicable. Convert BGR images to RGB for display. For PNG downloads, use `cv2.imencode(".png", result.output)` and download the encoded bytes on success.

## Landmark placement

| Key | Where to click |
|---|---|
| `left_eye`, `right_eye` | The center of each pupil, using the sides of the image |
| `chin` | The lowest point of the chin bone |
| `face_left`, `face_right` | The outer edges of facial skin at cheekbone level |
| `face_top` | The center of the forehead at the hairline |
| `neck_top` | The center of the neck just below the chin |
| `neck_bottom` | The center of the neck at shoulder or collar level |
| `mouth` | The center of the line where the lips meet |

| Effect | Required landmarks | Optional landmarks |
|---|---|---|
| GTA6 | `chin`, `face_left`, `face_right` | `face_top`, eyes |
| Squished Face | `face_top`, `chin`, `face_left`, `face_right` | |
| Frog Eyes | `chin`, `face_left`, `face_right`, at least one eye | Second eye |
| Sassy Face | `chin`, `face_left`, `face_right`, at least one eye | Second eye, `mouth` |

Left and right are the image's sides. If the left eye or left face edge has a greater x coordinate than its right counterpart, swap the points and inform the user.

All four effects support side profiles. Mark only the visible eye for a side profile. Either eye key is valid. The cheekbone-level edges in a profile are the front edge of the face and the edge near the ear. Frog Eyes and Sassy Face use their profile modes with one eye. Sassy Face skips the eyebrow lift in that mode. If the mouth point is absent, Sassy Face estimates it 75% of the way from eye level to the chin. GTA6 uses the face points to seed the person mask and the eyes to keep eye detail. It is a style filter, so its displacement analysis is empty. See [GTA6](GTA6.md).

Show placement errors from `run_effect_safely`, such as points that are too close together, or face edges too close to the centerline. Keep shared landmarks editable when an effect changes.

## Results and analysis

Competition Mode compares all four effects on the same image and landmarks, using each effect's current settings. For the selected effect, use these functions from `analysis`:

- `displacement_heatmap(result.dx, result.dy)`
- `draw_displacement_vectors(image, result.dx, result.dy)`
- `compare_interpolation_methods(image, result.dx, result.dy)` for nearest, bilinear, and bicubic interpolation
- `summarize_effect(result)` for the technique list and displacement statistics

Use `sample_images/training_samples/` for development and keep `sample_images/validation_images/` for checking unseen photos. The working resolution keeps landmark detection and previews responsive. Keep automatic detection tied to image loads.

## Slime mode and Photobooth controls

Slime mode and the Photobooth come with two controls. Their position is the UI designer's decision. Both are temporarily at the top of the sidebar in `main()` in `ui/app.py`. To move one, call its function wherever it should appear:

- `photobooth_button()`: the Photobooth button. Clicking it switches the main area to the photobooth view (`show_photobooth(image)` in `main()`), and clicking it again goes back. The view has its own Back to editing button.
- `slime_toggle()`: the Slime mode switch. It returns `True` when on. `main()` then calls `show_slime(image, settings)` instead of the normal effect view, with `settings` from `slime_settings()` (the slime sliders).

How the features work: [Slime mode and Photobooth](SLIME_VE_PHOTOBOOTH.md).

## Team workflow

- Develop UI changes on the `ui` branch and open a pull request into `main`. Direct pushes to `main` are disabled.
- Run pytest locally before opening the pull request. GitHub Actions runs the test suite on pull requests and pushes to `main` or `ui`. Tests must pass before merging.
- Discuss proposed changes to the `src/` core with the team first.
- Keep Python code free of comments and docstrings. Put explanations in project documentation.
