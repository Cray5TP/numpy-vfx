"""Kinetic typography: per-letter text animation rendered with PIL + numpy.

One skeleton (per-letter delay of 2 frames, 0 -> 15 frame key, out-cubic, sub-frame motion blur) with swappable modes:

    fade_up    rises from below            scatter   a clump in the middle spreads out
    scale_up   pops from 0, overshoots     blur_in   blurred -> sharp
    typewriter typing + cursor             neon      3-stage glow + irregular flicker-on
    glitch     horizontal slices + RGB split

    from npvfx.kinetic_type import Line, render_text, over
    layer = render_text((1080, 1920), [Line("Hello", 92, 620, font="path/to/Font.ttf")], t, mode="fade_up")   # (h, w, 4) premultiplied BGRA 0..1
    frame = over(background, layer)                                                                       # background: float BGR 0..1

Fonts: pass a .ttf/.otf path in `Line.font`; None falls back to Pillow's built-in font (no CJK glyphs).
`Line.weight` only applies to variable fonts with a single weight axis.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ._fonts import load_font
from .motion import EASE, subframe_times

FPS = 30
DELAY = 2 / FPS          # delay between letters (2 frames)
DUR = 15 / FPS           # time for one letter to fully arrive (key 0 -> 15 frames)
SUB = 6                  # motion-blur sub-frames


@dataclass(frozen=True)
class Line:
    text: str
    size: int
    weight: int = 600
    dy: float = 0.0              # offset down from the screen center, in multiples of the font size
    color: tuple = (255, 255, 255)
    tracking: float = 0.0        # extra letter spacing, in multiples of the font size
    start: float = 0.0           # time (s) at which this line starts
    font: str | None = None      # path to a .ttf/.otf file; None = Pillow's default font


@lru_cache(maxsize=64)
def _font(size: int, weight: int, name: str | None = None) -> ImageFont.FreeTypeFont:
    f = load_font(name, size)
    try:
        f.set_variation_by_axes([weight])
    except (OSError, AttributeError):
        pass                                                              # static font without a weight axis
    return f


@lru_cache(maxsize=512)
def _glyph(ch: str, size: int, weight: int, color: tuple, name: str | None = None) -> np.ndarray:
    """One letter as a premultiplied BGRA float image with padding for blur."""
    f, pad = _font(size, weight, name), size // 2
    l, _, r, _ = (int(v) for v in f.getbbox(ch))
    im = Image.new("RGBA", (max(1, r - l) + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((pad - l, pad), ch, font=f, fill=(*color, 255))
    a = np.asarray(im, np.float32) / 255
    a[..., :3] *= a[..., 3:]
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])


def layout(line: Line) -> list[tuple[str, float]]:
    """(letter, x of the letter's center relative to the line center); kerning is measured from the prefix length."""
    f = _font(line.size, line.weight, line.font)
    gap = line.tracking * line.size
    total = f.getlength(line.text) + gap * (len(line.text) - 1)
    return [(ch, f.getlength(line.text[:i]) + gap * i + f.getlength(ch) / 2 - total / 2) for i, ch in enumerate(line.text)]


def follower(i: int, n: int, t: float, order: str = "ltr", delay: float = DELAY, dur: float = DUR, seed: int = 0) -> float:
    """Progress 0..1 (before easing) of letter i. order: ltr, rtl, center (middle first), random (fixed by seed)."""
    k = {"ltr": i, "rtl": n - 1 - i, "center": abs(i - (n - 1) / 2)}.get(order)
    if k is None:
        idx = list(range(n))
        random.Random(seed).shuffle(idx)
        k = idx[i]
    return min(1.0, max(0.0, (t - k * delay) / dur))


def _paste(layer: np.ndarray, g: np.ndarray, cx: float, cy: float, scale: float, alpha: float, blur: float, weight: float) -> None:
    """Sub-frames are added and averaged (not composited over each other), hence weight = 1 / sub-frame count."""
    if alpha <= 0.003 or scale <= 0.01:
        return
    if abs(scale - 1) > 0.01:
        g = cv2.resize(g, (max(1, round(g.shape[1] * scale)), max(1, round(g.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    if blur > 0.4:
        g = cv2.GaussianBlur(g, (0, 0), blur)
    h, w = g.shape[:2]
    x0, y0 = round(cx - w / 2), round(cy - h / 2)
    H, W = layer.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa < xb and ya < yb:
        layer[ya:yb, xa:xb] += g[ya - y0:yb - y0, xa - x0:xb - x0] * (alpha * weight)


def _state(mode: str, u: float, size: int) -> dict:
    """Per-letter state for a mode. u = progress before easing. Keys: dy, scale, alpha, blur, spread (spacing factor around the center)."""
    e = EASE["out_cubic"](u)
    if mode == "fade_up":
        return dict(dy=(1 - e) * 0.35 * size, scale=1, alpha=e, blur=0, spread=1)
    if mode == "scatter":
        return dict(dy=0, scale=1, alpha=e, blur=0, spread=0.35 + 0.65 * e)
    if mode == "scale_up":
        return dict(dy=0, scale=EASE["out_back"](u), alpha=min(1, u * 4), blur=0, spread=1)
    if mode == "blur_in":
        return dict(dy=0, scale=1 + 0.08 * (1 - e), alpha=e, blur=(1 - e) * 0.12 * size, spread=1 + 0.25 * (1 - e))
    return dict(dy=0, scale=1, alpha=1 if u > 0 else 0, blur=0, spread=1)


def _exit(t: float, out_at: float | None, i: int) -> float:
    """Exit: from the left letter first, one frame apart, 8 frames of in-cubic (shorter than the entrance)."""
    if out_at is None:
        return 1.0
    return 1 - EASE["in_cubic"](min(1.0, max(0.0, (t - out_at - i / FPS) / (8 / FPS))))


def _draw(layer: np.ndarray, lines: list[Line], t: float, mode: str, order: str, out_at: float | None, weight: float) -> None:
    H, W = layer.shape[:2]
    for ln in lines:
        glyphs = layout(ln)
        lt = t - ln.start
        for i, (ch, x) in enumerate(glyphs):
            if ch == " ":
                continue
            s = _state(mode, follower(i, len(glyphs), lt, order), ln.size)
            k = _exit(t, out_at, i)
            _paste(layer, _glyph(ch, ln.size, ln.weight, ln.color, ln.font), W / 2 + x * s["spread"],
                   H / 2 + ln.dy * ln.size + s["dy"] - (1 - k) * 0.2 * ln.size, s["scale"], s["alpha"] * k, s["blur"], weight)


def render_text(shape: tuple[int, int], lines: list[Line], t: float, mode: str = "fade_up", order: str = "ltr",
                out_at: float | None = None, blur_sub: int = SUB) -> np.ndarray:
    """Text layer for one frame, shape = (h, w). Averages `blur_sub` sub-frames so only fast moments smear.
    Returns premultiplied BGRA float32 0..1."""
    if mode in SPECIAL:
        return SPECIAL[mode](shape, lines, t)
    layer = np.zeros((*shape, 4), np.float32)
    times = subframe_times(t, 1 / FPS, blur_sub) if blur_sub > 1 else [t]
    for ts in times:
        _draw(layer, lines, ts, mode, order, out_at, 1 / len(times))
    return layer


def _static(shape: tuple[int, int], lines: list[Line], visible: list[int] | None = None) -> np.ndarray:
    layer = np.zeros((*shape, 4), np.float32)
    H, W = shape
    for li, ln in enumerate(lines):
        for i, (ch, x) in enumerate(layout(ln)):
            if ch != " " and (visible is None or i < visible[li]):
                _paste(layer, _glyph(ch, ln.size, ln.weight, ln.color, ln.font), W / 2 + x, H / 2 + ln.dy * ln.size, 1, 1, 0, 1)
    return layer


def typewriter(shape: tuple[int, int], lines: list[Line], t: float, cps: float = 14, cursor_hz: float = 2.0) -> np.ndarray:
    """Typewriter: `cps` characters per second, 0.25 s pause on punctuation, then a thin blinking cursor."""
    visible = []
    for ln in lines:
        k, local = 0, t - ln.start
        for ch in ln.text:
            step = 1 / cps + (0.25 if ch in ",.?!…" else 0)
            if local < step:
                break
            local -= step
            k += 1
        visible.append(k)
    layer = _static(shape, lines, visible)
    li = next((j for j, ln in enumerate(lines) if visible[j] < len(ln.text)), len(lines) - 1)
    ln = lines[li]
    if visible[li] < len(ln.text) or int(t * cursor_hz * 2) % 2 == 0:
        f = _font(ln.size, ln.weight, ln.font)
        H, W = shape
        cx = int(W / 2 + f.getlength(ln.text[:visible[li]]) - f.getlength(ln.text) / 2 + ln.size * 0.08)
        cy = int(H / 2 + ln.dy * ln.size + ln.size * 0.55)
        layer[cy - int(ln.size * 0.45):cy + int(ln.size * 0.42), cx:cx + max(2, ln.size // 22)] = 1.0
    return layer


def neon(shape: tuple[int, int], lines: list[Line], t: float, color=(255, 64, 160), seed: int = 3) -> np.ndarray:
    """Neon: white core plus a 3-stage colored glow (narrow, medium, wide blur added together).
    For the first 0.7 s it flickers on irregularly, and afterwards it occasionally dips. `color` is RGB."""
    core = _static(shape, lines)
    a = core[..., 3]
    c = np.array(color[::-1], np.float32) / 255
    glow = sum(cv2.GaussianBlur(a, (0, 0), shape[0] * s) * g for s, g in ((0.003, 2.6), (0.012, 2.2), (0.04, 1.6)))[..., None] * c
    rng = random.Random(seed * 1000 + int(t * FPS))
    on = (1.0 if rng.random() < 0.35 + t else 0.08) if t <= 0.7 else (0.55 if rng.random() < 0.02 else 1.0)
    rgb = (core[..., :3] * 0.85 + c * a[..., None] * 0.6 + glow) * on    # glow is light, so it is added without alpha
    return np.dstack([rgb, a * on]).astype(np.float32)


def glitch(shape: tuple[int, int], lines: list[Line], t: float, settle: float = 0.6, seed: int = 7) -> np.ndarray:
    """Glitch: shifts horizontal bands and offsets red/blue channels, shrinking over `settle` seconds to clean text."""
    layer = _static(shape, lines)
    k = max(0.0, 1 - t / settle) ** 1.5
    if k <= 0:
        return layer
    H, W = shape
    rng = np.random.default_rng(seed * 1000 + int(t * FPS))
    out = layer.copy()
    for _ in range(14):
        y, h = int(rng.integers(0, H)), int(rng.integers(4, max(5, H // 30)))
        out[y:y + h] = np.roll(out[y:y + h], int(rng.normal(0, W * 0.06 * k)), axis=1)
    sh = max(1, int(W * 0.012 * k))
    out[..., 2] = np.roll(out[..., 2], sh, axis=1)
    out[..., 0] = np.roll(out[..., 0], -sh, axis=1)
    out[..., 3] = np.maximum(out[..., 3], out[..., :3].max(-1))
    return out * (0.0 if rng.random() < 0.3 * k else 1.0)              # occasionally a whole frame drops out


SPECIAL = {"typewriter": typewriter, "neon": neon, "glitch": glitch}


def over(bg: np.ndarray, layer: np.ndarray, size: int = 80, shadow: float = 0.55) -> np.ndarray:
    """Premultiplied text layer over a 0..1 BGR background. Instead of a label box, the area around the glyphs is softly darkened for legibility."""
    a = cv2.GaussianBlur(layer[..., 3], (0, 0), max(2, size * 0.12))
    dark = np.roll(a, max(1, size // 30), axis=0)[..., None] * shadow
    return (bg * (1 - dark)) * (1 - np.clip(layer[..., 3:], 0, 1)) + layer[..., :3]


def behind(bg: np.ndarray, layer: np.ndarray, alpha: np.ndarray, size: int = 80, outline: float = 0.0045, line_alpha: float = 0.9) -> np.ndarray:
    """Text behind an object: the fill hides behind the object (`alpha`, a 0..1 matte of the object, e.g. from a
    segmentation model) while a thin outline stays in front so the hidden letters remain readable. Order:
    background, filled text, restore the original where the object is, outline. outline=0 puts the text fully behind."""
    a = np.clip(alpha.astype(np.float32), 0, 1)[..., None]
    out = over(bg, layer, size) * (1 - a) + bg * a
    if outline <= 0:
        return out
    ta = np.clip(layer[..., 3], 0, 1)
    k = max(2, round(bg.shape[0] * outline))
    ring = (ta - cv2.erode(ta, np.ones((k, k), np.uint8)))[..., None] * a * line_alpha   # border visible only over the object
    return out * (1 - ring) + ring
