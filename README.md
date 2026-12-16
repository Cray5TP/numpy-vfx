<p align="center"><img src="assets/hero.png" alt="10 video transitions, every one under 60 ms per 1080p frame, measured" width="100%"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-191919?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-338ced?style=flat-square" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/tests-71_passing-00a888?style=flat-square" alt="71 tests passing">
  <img src="https://img.shields.io/badge/10_transitions-%3C60_ms_%2F_1080p_frame-e76624?style=flat-square" alt="under 60 ms per 1080p frame">
</p>

<h1 align="center">⚡ 10 video transitions,<br>every one under 60 ms per 1080p frame.</h1>

<h3 align="center">Transitions, easing, kinetic type and color grading on plain numpy / OpenCV frames. No engine, no GPU.<br>Measured at 1920x1080, median of 30 calls per effect, on a Ryzen 9 7950X3D.</h3>

<br>

<table align="center"><tr>
<td align="center" width="33%"><h2>⚡ 10 ms</h2><b>median transition, per 1080p frame</b><br><sub>slowest: <code>zoom_through</code> 58.5 ms</sub></td>
<td align="center" width="33%"><h2>🏁 6 of 10</h2><b>fit a 60 fps budget (16.7 ms)</b><br><sub>the other 4 are 18–59 ms, 17+ fps</sub></td>
<td align="center" width="33%"><h2>🎨 0.5–0.6 s</h2><b>per frame for a full color grade</b><br><sub>the slow part: 3 looks measured</sub></td>
</tr></table>

<p align="center"><a href="#-install">🚀 Install</a> · <a href="#-results">📊 Results</a> · <a href="#%EF%B8%8F-how-it-works">⚙️ How it works</a> · <a href="#-measure-your-own">🔬 Measure yours</a> · <a href="README.ko.md">🇰🇷 한국어</a></p>

<p align="center"><img src="assets/results.png" alt="ms per frame of 20 effects at 1920x1080, log scale" width="100%"></p>

<p align="center"><img src="assets/demo.gif" alt="All 10 transitions running at once between two generated frames" width="100%"></p>

<p align="center"><sub>All 10 transitions on two frames drawn in code. Regenerate with <code>python examples/demo.py</code>.</sub></p>

## 🙋 New here?

Video editors have effects like swipes between two clips, text that flies in letter by letter, and colour grading (the "movie look"). `numpy-vfx` gives you those effects as plain Python functions, so you can run them in a script on any picture or video frame, without a video editor or a graphics card. It is for people who make videos with code, such as automated shorts, explainer clips or batch processing. The headline "under 60 ms per 1080p frame" is a speed figure: making one transition picture at Full HD size takes less than about a seventeenth of a second. Video plays at 24 to 60 pictures per second, so the lower the time, the faster you can render a whole clip.

### 📖 Words used here

- **numpy / OpenCV**: two free Python libraries for working with pictures as grids of numbers.
- **Frame**: one single picture of a video. A video is many frames shown quickly.
- **Transition**: an effect that moves from one clip or picture to the next, like a swipe or zoom.
- **`p` (progress)**: a number from 0 to 1 that says how far the transition is. 0 shows the first picture, 1 the second.
- **1080p / 1920x1080**: Full HD picture size, 1920 dots wide and 1080 dots high.
- **ms (millisecond) / fps**: a thousandth of a second; frames per second.
- **60 fps budget (16.7 ms)**: to play smoothly at 60 pictures per second, each picture must be ready in about 16.7 ms.
- **Median / warm-up**: the middle of many measurements; warm-up calls are practice runs that are not counted.
- **Easing**: a way of making motion start or end gently instead of moving at a constant speed.
- **Kinetic type**: text that animates, for example letters that fade in one by one.
- **Colour grading / look / LUT (`.cube`)**: changing the colours of a video for a mood, such as teal and orange. A LUT is a saved table that applies such a look quickly.
- **Vignette / grain / bloom / halation**: darker corners, film-like noise, a soft glow around bright spots, and a reddish glow around highlights.
- **BGR**: the order OpenCV stores colours in: blue, green, red (the reverse of what many people expect).
- **uint8 / float32**: two ways to store a number for each colour: whole numbers from 0 to 255, or decimals from 0 to 1.
- **GPU / GLSL / shader / OpenGL**: the graphics card and the small programs that run on it. Not needed here except for the optional GLSL runner.
- **Depth map / relighting / ray marching**: a picture showing how far each point is, used to add new light and shadows to a flat image.
- **Motion blur / sub-frame**: the smear that moving objects have; sub-frames are extra small steps inside one frame used to draw it.
- **Face detector (YuNet) / ONNX**: a small AI model that finds faces so they can be blurred. The `.onnx` file is the model itself.
- **ffmpeg**: a free program that reads and writes video files.
- **Pillow / CJK**: a Python picture library; CJK means Chinese, Japanese and Korean characters.
- **pytest**: a tool that runs the automatic checks.

## Before → After

<p align="center"><img src="assets/before-after.png" alt="Before and after" width="100%"></p>

Left: a frame drawn in code, ungraded. Right: the same frame through `npvfx.grade.apply(frame, "teal_orange")` (split-tone grade, vignette, light grain). Made with `python analysis/before_after.py`.

## 🤔 Why

Most video-effect code lives inside an editor or a shader pipeline. These are plain functions: give them two numpy frames and a progress `p`, get a frame back. They work in a script, a notebook or a render loop, and the cost per frame is small enough to read off a table.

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

## 🚀 Install

<p align="center"><img src="assets/terminal.gif" alt="python analysis/bench.py and pytest with real output" width="88%"></p>

```bash
pip install numpy-vfx            # numpy, opencv-python, pillow
pip install "numpy-vfx[gl]"      # + moderngl for the GLSL transition runner
```

From a checkout: `pip install -e .` (or run with `PYTHONPATH=src`).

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


## 📊 Results

Every effect run on generated 1920x1080 frames (gradients, shapes, text drawn in code), 3 warm-up calls, then the median of 30 timed calls, one process, on a Ryzen 9 7950X3D (numpy 2.4.6, OpenCV 5.1.0, Python 3.12, Windows). Transitions at `p = 0.5`; grades are `grade.apply` on float32; kinetic type is `render_text` + `over` for one 9-letter line.

- **Transitions: 1.1–58.5 ms.** Median 10 ms. 6 of 10 fit a 60 fps budget on one frame at a time.
- **Kinetic type: 118.5–382 ms.** `neon` and `blur_in` are the expensive modes (extra blurs).
- **Color grades: 507.3–608.4 ms.** Rendering 1 s of 30 fps video through a look costs about 15–18 s (computed, 30 x ms). A transition on the same second costs at most 1.8 s.

**How to read the numbers.** Time per frame: lower is better. To play smoothly at 60 fps one frame must be ready in 16.7 ms, so a transition under that (6 of 10 here) could run live; the slower ones are fine for rendering a video file, just not in real time. Colour grades take about half a second per frame, which is why 1 s of 30 fps video costs 15 to 18 s: good for finished videos, too slow for live preview. The "1 s of video" row is simply 30 frames times the time per frame.

<table><tr>
<td width="50%"><img src="assets/fig1.png" alt="Fig. 1 transitions"><br><sub><b>Fig. 1</b> All 10 transitions, 1.1–58.5 ms per frame.</sub></td>
<td width="50%"><img src="assets/fig2.png" alt="Fig. 2 grades"><br><sub><b>Fig. 2</b> Three grades, about half a second each.</sub></td>
</tr><tr>
<td><img src="assets/fig3.png" alt="Fig. 3 kinetic type"><br><sub><b>Fig. 3</b> Seven kinetic-type modes, 118.5–382 ms.</sub></td>
<td><img src="assets/fig4.png" alt="Fig. 4 render time"><br><sub><b>Fig. 4</b> Render time for 1 s of 30 fps video (computed).</sub></td>
</tr></table>

## 🔬 Measure your own

```bash
python analysis/bench.py                                  # writes analysis/results.json
python assets/src/build.py && python assets/src/render.py  # redraw the figures (needs playwright)
```

## ⚙️ How it works

- A transition is `fn(a, b, p) -> frame` with `p` from 0 to 1; `a` at 0, `b` at 1. Most are a few `cv2.warpAffine` / `cv2.remap` / mask blends, which is why they cost milliseconds.
- `grade.apply` runs Resolve-style nodes in float32 over the whole frame (plus bloom, halation, grain), so its cost scales with pixels and node count. Bake a look into a `.cube` LUT with `write_cube` for the per-pixel part.
- Kinetic type draws each letter as a premultiplied BGRA sprite, moves it, and averages 6 sub-frames for motion blur. That multiplier is the main cost.

## ⚠️ Limits

- One machine (16-core CPU, OpenCV uses several threads). A laptop will be slower; run `analysis/bench.py` and compare.
- Numbers move a little between runs: the slowest transition measured 43.1, 48.5 and 58.5 ms in three runs while I built this. Read them as "tens of milliseconds", not exact.
- Transitions were timed at `p = 0.5` only, and `glitch` / `iris` / `zoom_through` cost depends on `p` and on the content.
- Grades and kinetic type are not real-time at 1080p on the CPU. The optional GLSL runner (`gl_transitions`) was not benchmarked here.
- The benchmark uses synthetic frames, not camera footage.

## ⭐ If this helped

Star the repo so others find it, and post your `analysis/results.json` in an issue.

## 📄 License

MIT, see [LICENSE](LICENSE). The YuNet model and gl-transitions shaders have their own licenses (see above).
