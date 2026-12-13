# numpy-vfx

Video-effect building blocks that work on plain numpy / OpenCV frames. No engine, no GUI, no GPU needed
(an optional GLSL runner is included). Import name: `npvfx`.

![demo](docs/demo.gif)

(`python examples/demo.py` regenerates this GIF from two generated gradient frames.)

## Install

```bash
pip install numpy-vfx            # numpy, opencv-python, pillow
pip install "numpy-vfx[gl]"      # + moderngl for the GLSL transition runner
```

From a checkout: `pip install -e .` (or run with `PYTHONPATH=src`).

## Modules

| Module | What it does |
|---|---|
| `npvfx.motion` | Easing curves (CSS-style bezier, back, bounce, elastic...), closed-form springs, keyframes, stagger, beat/frame helpers, camera shake / punch / hand-held drift. Pure Python, no dependencies. |
| `npvfx.transitions` | Two-frame transitions: `whip`, `zoom_through`, `spin`, `iris`, `flood`, `wipe`, `blur_dissolve`, `glitch`, `blinds`, `leak`, plus `flash`, wobbling 3D letters and a hand-drawn line. |
| `npvfx.cuts` | Transitions that hide a cut with motion: zoom cut, speed ramps, U-shaped beat ramps, hole zoom, jigsaw. Work on short in-memory `Clip`s (`Clip.load` uses ffmpeg). |
| `npvfx.kinetic_type` | Per-letter text animation (fade_up, scatter, scale_up, blur_in, typewriter, neon, glitch) with sub-frame motion blur; text behind objects. |
| `npvfx.grade` | Resolve-style color nodes (lift/gamma/gain, contrast, vibrance, split tone, hue vs sat, bleach), eight looks, `.cube` LUT export, ffmpeg video helper. |
| `npvfx.anime_composite` | Anime "satsuei" compositing: para gradient, incident light, light shafts, diffusion, bloom, halation, rim light, wrap light, foot shadow, reflections, grain. |
| `npvfx.relight` | 2D relighting from a depth map: normals, cast shadows (height-map ray marching), ambient occlusion, fog, depth of field, multi-plane layer split. |
| `npvfx.face_blur` | Face pixelation for photos and video with OpenCV's YuNet detector (you supply the model file). |
| `npvfx.gl_transitions` | Offscreen GLSL transition runner (moderngl) with three original shaders; can load gl-transitions files from a folder. |

## Quick start

```python
import cv2
from npvfx import transitions, motion

a, b = cv2.imread("a.png"), cv2.imread("b.png")            # BGR uint8, same size
for i in range(30):
    p = motion.EASE["in_out"](i / 29)
    cv2.imwrite(f"out_{i:02d}.png", transitions.whip(a, b, p, "left"))
```

Every two-frame transition returns `a` at `p=0` and `b` at `p=1`.

```python
from npvfx.kinetic_type import Line, render_text, over
layer = render_text((1080, 1920), [Line("Hello", 120, font="path/to/Font.ttf")], t=0.5, mode="fade_up")
frame = over(background_float_bgr, layer)                  # background: float32 BGR 0..1
```

```python
from npvfx.grade import apply
graded = apply(frame_float_bgr, "film_2383")               # float32 BGR 0..1 in and out
```

## Conventions

* Frames are **BGR** (OpenCV order). Modules say whether they take uint8 or 0..1 floats; colors given as hex strings are RGB hex.
* Lengths in `anime_composite` / `relight` are fractions of the frame height, so results look the same at any resolution.
* Constants in `LOOKS` and the module-level tuples are starting values tuned by eye. Edit them per scene.
* **Fonts**: functions that draw text take a font file path (`font=`, `Line.font`). `None` falls back to Pillow's built-in
  font, which has no CJK glyphs. Pillow >= 10.1 is required for that fallback.
* **ffmpeg** (on `PATH`) is needed only by `Clip.load`, `grade.video` / `grade.frame_at` (for video) and `face_blur.blur_video`.

## Face blur: getting the model

`npvfx.face_blur` uses OpenCV's YuNet face detector and does **not** bundle the model. Download
`face_detection_yunet_2023mar.onnx` from the OpenCV Zoo
(<https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>), read the license file in that folder,
and pass the path:

```python
from npvfx.face_blur import blur_image
blur_image("in.jpg", "out.jpg", model_path="face_detection_yunet_2023mar.onnx", check="boxes.jpg")
```

YuNet is a frontal-face detector: full profiles, bowed heads and faces under ~15 px can be missed. Inspect the `check`
image and add missed regions with `extra=[(x, y, w, h)]`. This is a convenience tool, not a guarantee of anonymization.

## GLSL transitions

```python
from npvfx.gl_transitions import GL
gl = GL(640, 360)                                          # needs an OpenGL 3.3 context
out = gl.render("InkWipe", a_rgb, b_rgb, 0.5)              # RGB uint8 frames
```

Built in: `ZoomFlash`, `ShakeFlash`, `InkWipe` (original, MIT). To use shaders from
[gl-transitions](https://github.com/gl-transitions/gl-transitions) (MIT, per-file authors), clone that repo yourself and
pass `GL(w, h, shader_dir="path/to/gl-transitions/transitions")`. Those shaders are not bundled.

## Tests

```bash
pip install pytest
pytest
```

The GL tests are skipped when `moderngl` or an OpenGL context is missing; the YuNet test runs only if
`NPVFX_YUNET_MODEL` points to the model file.

## License

MIT, see [LICENSE](LICENSE). The YuNet model and gl-transitions shaders have their own licenses (see above).
