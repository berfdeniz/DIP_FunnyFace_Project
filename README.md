# Funny Face — Face Transformation Competition

CS4007 Digital Image Processing, Fall 2026 — Challenge 3.

A photo booth that uses geometric transformations, interpolation, masking, and blending to create four effects: Giraffe Neck, Squished Face, Frog Eyes, and Sassy Face.

## Setup and run

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run ui/app.py
```

Open the address shown in the terminal. Upload a photo from `training_samples/`, select an effect, and adjust any landmarks by clicking the Before image. Use Competition Mode to compare all four effects, or open Technical Analysis to inspect the selected effect.

## Development

- Image processing core: `src/`
- Streamlit interface: `ui/`
- [UI integration guide](docs/UI_ENTEGRASYON.md)
