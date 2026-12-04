# Funny Face — Face Transformation Competition

CS4007 Digital Image Processing, Fall 2026 — Challenge 3.

A photo booth that uses geometric transformations, interpolation, masking, and blending to create four effects: GTA VI, Squished Face, Frog, and Sassy Face.

## Setup and run

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run ui/app.py
```

Open the address shown in the terminal. Upload a photo from `sample_images/training_samples/` or `sample_images/validation_images/`, and select an effect. Automatic uses detected points and recommended settings. In Manual, drag the numbered points on the Before image. If a required point is missing, click where the prompt directs you. Open Technical Analysis to inspect the selected effect.

Turn on **Slime mode** in the sidebar to play with the photo like slime: press and hold to push it in and drag to stretch it. When you let go, the stroke jiggles like jelly and settles on its new shape; every stroke builds on the last one until you press **Start over**. The live preview runs in the browser with WebGL 2; the browser sends the brush steps it applied to Python, which replays them with the same formulas (`src/effects/slime.py`) to produce the downloadable PNG and the technical analysis.

Press **Photobooth** to get every effect in one black-and-white photo booth strip, ready to download. Details: [Slime mode and Photobooth](docs/SLIME_VE_PHOTOBOOTH.md).

## Development

- Image processing core: `src/`
- Streamlit interface: `ui/`
- [UI integration guide](docs/UI_ENTEGRASYON.md)
