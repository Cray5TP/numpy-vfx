"""Node-style color grading (contrast / color -> saturation -> look -> glow -> grain), modeled on DaVinci Resolve.

    from npvfx.grade import apply, LOOKS
    out = apply(frame_float_bgr, "film_2383", seed=0)           # 0..1 float BGR in and out

Color values (lift, gain, tint) are given in RGB order like the Resolve wheels, images are BGR.
The numbers in LOOKS are starting values from public tutorials; tune them against your footage.
The "food" looks are deliberately mild so colors stay close to the real thing.
`video` / `sheet` / `frame_at` shell out to ffmpeg / ffprobe, which must be on PATH.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ._fonts import load_font
from .anime_composite import bloom, finish, halation, luma, read, write

PIVOT = 0.435          # default contrast pivot (as in Resolve)


def _rgb(v) -> np.ndarray:
    return np.asarray(v, np.float32)[::-1]          # values come in as RGB; flip to the BGR axis


def lgg(img, lift=(0, 0, 0), gamma=(1, 1, 1), gain=(1, 1, 1), offset=(0, 0, 0)) -> np.ndarray:
    """Primary wheels. Gain multiplies (black stays), lift pushes the darks keeping the bright end fixed, gamma is a mid-tone power."""
    x = img * _rgb(gain) + _rgb(offset)
    x = x + _rgb(lift) * (1 - x)
    return np.clip(x, 0, 1) ** (1 / _rgb(gamma))


def contrast(img, c: float, pivot: float = PIVOT) -> np.ndarray:
    """Contrast around a pivot, with both ends softly compressed so highlights do not clip to white (imitates Resolve's roll-off)."""
    x = (img - pivot) * c + pivot
    return np.where(x > 0.9, 0.9 + 0.1 * np.tanh((x - 0.9) / 0.1), np.where(x < 0.03, 0.03 * np.exp((x - 0.03) / 0.03), x))


def curve(img, pts) -> np.ndarray:
    """Piecewise-linear tone curve through points [(in, out), ...]."""
    xs, ys = zip(*pts)
    return np.interp(img, xs, ys).astype(np.float32)


def saturation(img, s: float) -> np.ndarray:
    y = luma(img)
    return y + (img - y) * s


def vibrance(img, amount: float) -> np.ndarray:
    """Color boost that lifts only low-saturation colors; already rich reds (the first to clip in food) stay nearly untouched."""
    chroma = img.max(-1, keepdims=True) - img.min(-1, keepdims=True)
    return saturation(img, 1 + amount * (1 - chroma) ** 2)


def split_tone(img, shadow=(0, 0, 0), high=(0, 0, 0)) -> np.ndarray:
    """Add different colors to shadows and highlights (teal and orange, warm highlights)."""
    l = luma(img)
    return img + _rgb(shadow) * (1 - l) ** 2 + _rgb(high) * l ** 2


def hue_sat(img, bands: dict[float, float], width: float = 28) -> np.ndarray:
    """Hue vs Sat curve: {hue angle in degrees: saturation multiplier}. Red 0, orange 30, yellow 55, green 120, cyan 180, blue 220."""
    hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_BGR2HSV)
    mult = np.ones(hsv.shape[:2], np.float32)
    for deg, m in bands.items():
        d = np.abs((hsv[..., 0] - deg + 180) % 360 - 180)
        mult += (m - 1) * np.exp(-(d / width) ** 2)
    hsv[..., 1] = np.clip(hsv[..., 1] * mult, 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def bleach(img, amount: float) -> np.ndarray:
    """Bleach bypass: overlay a black-and-white copy. Silvery, desaturated, high contrast."""
    g = np.repeat(luma(img), 3, -1)
    over = np.where(img < 0.5, 2 * img * g, 1 - 2 * (1 - img) * (1 - g))
    return img + (over - img) * amount


# A look is a list of (function, kwargs) in node order. "color" is per-pixel, so it can be baked into a LUT;
# "light" steps look at neighbouring pixels and cannot go into a LUT.
LOOKS = {
    "original":    dict(color=[], light={}),
    "food_clean":  dict(color=[(lgg, dict(gain=(1.03, 1.0, 0.97))), (contrast, dict(c=1.08)),
                               (split_tone, dict(shadow=(-0.006, 0, 0.012), high=(0.03, 0.015, -0.01))),
                               (vibrance, dict(amount=0.15)), (hue_sat, dict(bands={0: 0.95, 120: 1.06}))],
                        light=dict(vignette=0.08)),
    "food_warm":   dict(color=[(lgg, dict(gain=(1.06, 1.01, 0.93), lift=(0.01, 0.005, 0))), (contrast, dict(c=1.12)),
                               (split_tone, dict(shadow=(-0.01, 0, 0.015), high=(0.05, 0.025, -0.02))),
                               (vibrance, dict(amount=0.2)), (hue_sat, dict(bands={0: 0.93, 45: 1.12, 120: 1.05}))],
                        light=dict(halation=0.10, vignette=0.15)),
    "teal_orange": dict(color=[(contrast, dict(c=1.15)), (split_tone, dict(shadow=(-0.08, 0.025, 0.09), high=(0.08, 0.025, -0.07))),
                               (saturation, dict(s=0.95)), (hue_sat, dict(bands={25: 1.12, 190: 1.25, 120: 0.75}))],
                        light=dict(vignette=0.18, grain=0.008)),
    "game_punch":  dict(color=[(curve, dict(pts=[(0, 0), (0.25, 0.19), (0.75, 0.82), (1, 1)])), (contrast, dict(c=1.12)),
                               (split_tone, dict(shadow=(-0.02, 0.01, 0.03))), (saturation, dict(s=1.12)), (vibrance, dict(amount=0.12))],
                        light=dict(bloom=(0.80, 0.35), vignette=0.2, grain=0.008)),
    "anime_mv":    dict(color=[(lgg, dict(lift=(0.005, 0.005, 0.025), gain=(1.03, 1.0, 0.98))), (contrast, dict(c=1.08)),
                               (split_tone, dict(shadow=(0.01, -0.01, 0.05), high=(0.04, 0.02, -0.01))),
                               (vibrance, dict(amount=0.3))],
                        light=dict(bloom=(0.70, 0.30), halation=0.25, vignette=0.12, grain=0.006)),
    "film_2383":   dict(color=[(lgg, dict(lift=(0.03, 0.04, 0.04), gamma=(1.0, 1.02, 1.0))), (contrast, dict(c=1.2)),
                               (split_tone, dict(shadow=(-0.01, 0.01, 0.015), high=(0.04, 0.02, -0.03))),
                               (saturation, dict(s=0.85)), (hue_sat, dict(bands={0: 0.9}))],
                        light=dict(halation=0.30, vignette=0.25, grain=0.03)),
    "bleach":      dict(color=[(bleach, dict(amount=0.6)), (contrast, dict(c=1.12)), (saturation, dict(s=0.8))],
                        light=dict(vignette=0.2, grain=0.015)),
}
LABEL = {"original": "Original", "food_clean": "Food clean", "food_warm": "Food warm", "teal_orange": "Teal & orange",
         "game_punch": "Game punch", "anime_mv": "Anime MV", "film_2383": "Film 2383-ish", "bleach": "Bleach bypass"}


def color(img: np.ndarray, look: str) -> np.ndarray:
    """Only the per-pixel color nodes of a look (the part that can be baked into a LUT)."""
    img = img.astype(np.float32, copy=False)                              # OpenCV color conversions reject float64
    for fn, kw in LOOKS[look]["color"]:
        img = fn(img, **kw)
    return np.clip(img, 0, 1)


def apply(img: np.ndarray, look: str, seed: int = 0) -> np.ndarray:
    """Whole look on one frame. Order: color -> bloom -> halation -> vignette and grain (last, so blur cannot erase them)."""
    img = color(img, look)
    light = LOOKS[look]["light"]
    if "bloom" in light:
        img = bloom(img, threshold=light["bloom"][0], amount=light["bloom"][1])
    if light.get("halation"):
        img = halation(img, amount=light["halation"])
    return finish(img, ca=0.0, vignette=light.get("vignette", 0.0), grain=light.get("grain", 0.0), seed=seed)


def write_cube(look: str, path: str, n: int = 33) -> None:
    """Bake only the color nodes into an n^3 .cube LUT (red changes fastest), usable in Resolve or ffmpeg lut3d."""
    v = np.linspace(0, 1, n, dtype=np.float32)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")                        # last axis (r) varies fastest
    grid = np.stack([b, g, r], -1).reshape(n * n, n, 3)
    out = color(grid, look).reshape(-1, 3)[:, ::-1]                       # BGR -> RGB
    lines = [f'TITLE "npvfx {look}"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def frame_at(src: str, t: float, width: int = 960) -> np.ndarray:
    """One frame of an image or video (via ffmpeg) at time t, resized to `width`, as float BGR 0..1."""
    if Path(src).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        img = read(src)
    else:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", src, "-frames:v", "1", "-f", "image2pipe",
                              "-vcodec", "png", "-"], capture_output=True, check=True).stdout
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255


def label(img8: np.ndarray, text: str, font: str | None = None) -> np.ndarray:
    """Draw a caption on a BGR uint8 image. `font` = path to a .ttf/.otf file (None = Pillow's default font)."""
    pil = Image.fromarray(cv2.cvtColor(img8, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = load_font(font, max(18, img8.shape[0] // 18))
    d.text((14, 10), text, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def sheet(src: str, out: str, t: float, looks: list[str] | None = None, cols: int = 4, font: str | None = None) -> None:
    """Write a contact sheet of every look (or `looks`) applied to one frame of `src`."""
    looks = looks or list(LOOKS)
    base = frame_at(src, t, 640)
    tiles = [label((apply(base, k) * 255).astype(np.uint8), LABEL.get(k, k), font) for k in looks]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    write(out, np.vstack(rows))


def video(src: str, out: str, look: str, start: float = 0, dur: float = 6, width: int = 1280, tag: str | None = None,
          font: str | None = None) -> None:
    """Decode with ffmpeg, grade with numpy, re-encode. Output is tagged BT.709 (1-1-1). `tag` stamps a caption on every frame."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", src], capture_output=True, text=True, check=True).stdout.split(",")
    sw, sh = int(probe[0]), int(probe[1])
    w, h = width, round(sh * width / sw / 2) * 2
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", src, "-vf", f"scale={w}:{h},fps=30",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30",
                            "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", out],
                           stdin=subprocess.PIPE)
    i = 0
    while raw := dec.stdout.read(w * h * 3):
        f = np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
        g = (apply(f, look, seed=i) * 255 + 0.5).astype(np.uint8)
        enc.stdin.write((label(g, tag, font) if tag else g).tobytes())
        i += 1
    enc.stdin.close()
    enc.wait()
    dec.wait()
