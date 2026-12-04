# GTA6

Files: `src/effects/gta6.py`, `tests/test_gta6.py`, `assets/gta6_logo.png`.

GTA6 turns the portrait into a poster in the style of the game's promotional art: smooth painted skin, ink outlines, a warm sunset grade, a sunset-and-palms background, and the logo in the bottom-right corner. Unlike the other three effects it is a style filter, not a geometric transform, so `dx` and `dy` are zero and the displacement panels in Technical Analysis stay empty.

The logo is the game's trademark and is used for this course project only.

## Pipeline

1. **Painted look.** Four passes of a bilateral filter smooth the skin while keeping edges.
2. **Colour grade (colour photos).** In LAB:
   - Soft posterization: lightness is quantized to 7 levels with a smooth step between levels, then mixed 45/55 with the original lightness.
   - An S-curve raises contrast.
   - Chroma is boosted (`colour_boost`).
   - Split toning: shadows shift toward blue-purple, mid-tones and highlights toward warm pink-orange. The warm shift is scaled by each pixel's own chroma, so whites (eyes, teeth, shirts) stay white.
   - A sunset light (pink at the top, orange at the bottom) is added with a screen blend.
3. **Black-and-white photos.** They have no colour to grade, so lightness is mapped through a purple-pink-orange gradient map instead.
4. **Ink lines.** XDoG (a thresholded difference of Gaussians) on the smoothed image gives the outlines. Specks smaller than a size threshold are removed with connected components. `line_strength` scales the ink.
5. **Eyes.** Around each eye a soft mask skips posterization, keeps lightly smoothed detail and weakens the ink, so the eyes do not turn into flat blobs.
6. **Person mask.** GrabCut separates the person from the backdrop. Its seed mask comes from the landmarks:
   - The image's top border, and its sides above the chin, are definite background.
   - The head and a wide shoulder area are probable foreground.
   - The face core and a torso trapezoid down to the bottom edge are definite foreground, so clothes and shoulders are always kept.
   - A second GrabCut pass treats a thin ring around the first result (inside a head area) as probable foreground, which brings back hair.
   - Opening, closing and connected components clean the result. Components at least 8% the size of the largest are kept, so separate pieces such as a lit shoulder survive.
   - The mask is cached per photo and landmark set, so moving a slider does not rerun GrabCut.
7. **Background.** A procedural sunset is drawn: sky gradient, sun glow, sea with highlights, a city skyline and three palm silhouettes (Bezier trunks and fronds). It uses a fixed random seed, so it is the same every time. The person is alpha-blended over it with the feathered mask.
8. **Logo.** The logo is resized to 22% of the image width and alpha-blended into the bottom-right corner with a margin.

The logo file was cut out of an image with a baked-in checkerboard: the light, unsaturated checkerboard pixels connected to the border were made transparent, and the white letters, which are enclosed by coloured outlines, stayed opaque.

## Settings

- `line_strength` (0 to 1, default 1): ink outline strength.
- `colour_boost` (1 to 2, default 1.35): chroma boost.
- `background`: `sunset` (replace the backdrop) or `original`.
- `logo`: `on` or `off`.

## DIP techniques

Edge-preserving smoothing (bilateral filter), intensity transforms (posterization, tone curve, split toning, gradient map), edge detection (XDoG), connected components, GrabCut segmentation, procedural drawing and alpha blending.
