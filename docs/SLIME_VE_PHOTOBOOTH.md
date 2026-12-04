# Slime Mode and Photobooth

How the two extra features work, for the report, the presentation and anyone changing the code.

## Slime mode

Files: `src/effects/slime.py` (algorithm), `ui/slime.js` (live preview), `ui/app.py` (`show_slime`, `slime_toggle`), `tests/test_slime.py`.

The user kneads the photo like slime. Pressing pushes the area in, dragging stretches it, and every stroke builds on the previous ones until **Start over**. When the pointer is released, the last stroke jiggles like jelly and settles on its new shape.

### Displacement field

All deformation is stored as one accumulated displacement field `D` (two float arrays, `dx` and `dy`). Rendering uses backward mapping: output pixel `p` shows the original photo at `p + D(p)`, sampled with bilinear interpolation (`cv2.remap`). At the start `D = 0`.

### Brush steps

Every stroke is a sequence of small brush steps `d`. Each step uses a Gaussian brush around a point `m`:

```
w(p) = exp(-|p - m|² / (2σ²)),   σ = radius / 2,   w = 0 beyond 4σ
```

- **Press:** `d(p) = a · w(p) · (p − m)`. Pixels near `m` sample from farther away, so the content shrinks toward `m` and the area looks pushed in. The dent deepens while the button is held: the total depth is `strength · MAX_DEPTH · (HOLD_BASE + (1 − HOLD_BASE)(1 − e^(−t/HOLD_TAU)))`, and each frame adds the growth since the previous frame as `a`.
- **Drag:** `d(p) = −(b − a) · w(p)` with `m = b`, when the brush moves from `a` to `b`. At `p = b` the source is `a`, so the slime under the brush is carried along (a forward warp, like Photoshop's Liquify). Moves are split into steps of at most `DRAG_STEP · radius` (`drag_substeps`).
- **Viscosity:** the brush trails the pointer, `b ← b + (pointer − b)(1 − e^(−Δt/VISCOSITY))` each frame, so fast moves stretch the slime out behind the pointer like something pulled through goo.

### Composing steps

Each step is composed into the field so earlier deformation stays in place:

```
D'(p) = d(p) + D(p + d(p))
```

`D(p + d(p))` is read with bilinear interpolation and a replicated border (`SlimeField._sample`). Only the brush's bounding box is updated, which keeps it fast.

Two properties matter:

- **No blur from repeated kneading.** The photo is resampled only once, at render time, no matter how many strokes there are. Untouched areas stay pixel-identical (tested).
- **No folding from a single step.** With `|b − a| ≤ 0.2 · radius = 0.4σ` and the Gaussian's steepest slope `1/(σ√e)`, a drag step's Jacobian stays positive. A press step stays positive for `a < 2.7`, and the deepest press is 0.6. A composition of fold-free maps is fold-free. Very heavy kneading can squeeze content into lines thinner than a pixel. There the discrete Jacobian (central differences) can come out negative even though the image shows no tearing, so the tests check every single step and check that heavy kneading stays finite.

### Wobble after release

When the pointer is released, the change made by that stroke oscillates around the new shape:

```
D(t) = D_after + (D_after − D_before) · k(t),   k(t) = −A · e^(−t/τ) · sin(2πft)
```

`k(0) = 0`, so nothing jumps at release. The slime first snaps back a little, then overshoots and settles (damped harmonic motion). The animation stops once `e^(−t/τ)` falls below `SETTLE_LEVEL`. The sliders set `f` (wobble speed) and `τ` (settle time). The Technical Analysis toggle plots `k(t)`.

### Browser and Python

Streamlit reruns the whole script on every interaction, so a smooth live preview has to run in the browser. `ui/slime.js` keeps `D` in a float texture (WebGL 2 with `EXT_color_buffer_float`) and evaluates the same formulas in shaders. It records every step it applies (`[0, x, y, a]` for a press, `[1, ax, ay, bx, by]` for a drag) and sends the list to Python. Python replays the steps with `SlimeField.apply_stroke` to produce the downloadable PNG and the technical analysis. In a browser test the browser frame and the Python PNG differed by 0.27/255 on average.

The constants (`MAX_DEPTH`, `HOLD_BASE`, `HOLD_TAU`, `DRAG_STEP`, `VISCOSITY`, `WOBBLE_AMPLITUDE`) are defined once in `slime.py` and passed to the browser, so the two sides cannot drift apart.

## Photobooth

Files: `src/photobooth.py`, `ui/app.py` (`photobooth_button`, `show_photobooth`, `photobooth_frames`), `tests/test_photobooth.py`.

The Photobooth button applies every effect to the uploaded photo with its current settings and stacks the results in one black-and-white strip, like a photo booth print. The strip holds only the transformed photos: every effect, plus the slime result if the photo has been kneaded. An effect whose landmarks are missing or invalid is skipped, and a warning says why. The strip replaces the main area, is scaled to fit the screen height without scrolling, and can be downloaded as a PNG.

The strip is printed out of a slot like a real booth. A black brushed-metal plate with a slit in the middle appears, and the strip slides down out of the slit in 8 short pushes with pauses in between, like a printer motor. A wrapper with `overflow: hidden` that starts at the centre line of the slit hides the part of the strip that has not come out yet, and it sits in front of the lower half of the plate, so the paper comes out of the slit itself. The whole print takes `PRINT_SECONDS` (3.6 s). Then the plate fades out and the strip stays in place. It is plain CSS (`@keyframes`, built by `print_keyframes()` in `ui/app.py`) with no JavaScript and no dependency. With the operating system's reduce-motion setting on, the strip appears directly. Only the display is animated; the downloaded PNG is unchanged.

Processing for each frame (`booth_frame`):

1. **Resize** to the strip width with area interpolation (`cv2.INTER_AREA`), keeping the aspect ratio.
2. **Grayscale** with luminance weights: `Y = 0.299 R + 0.587 G + 0.114 B` (`to_gray`).
3. **Contrast** with CLAHE, local histogram equalization with clip limit 1.0 on 8×8 tiles, mixed 50/50 with the plain grayscale (`boost_contrast`). The softer contrast keeps the smooth, interpolated areas of the warps from standing out.
4. **Vignette:** multiply by a radial mask `1 − s · r²/2` (r normalized so the corners are 1), which darkens the edges (`vignette_mask`).
5. **Film grain:** add Gaussian noise (σ = 6) with a fixed seed per frame, so the same input always gives the same strip (`add_grain`).

`make_strip` places the frames on light paper with an even border and gaps between them.
