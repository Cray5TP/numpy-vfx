"""Frame transitions, animated text and hand-drawn lines.

Every transition takes two BGR uint8 frames ``a`` (outgoing), ``b`` (incoming) and a progress ``p`` in 0..1 and
returns one frame. At p=0 the result equals ``a``, at p=1 it equals ``b``.
Most of the time a plain cut is the right choice: use these only when they carry meaning.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ._fonts import load_font


def ease(p: float) -> float:
    """Slow -> fast -> slow (in-out cubic)."""
    p = min(1.0, max(0.0, p))
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def out_back(p: float) -> float:
    """Slight overshoot then settle: a snappy pop-in."""
    p = min(1.0, max(0.0, p)) - 1
    return 1 + 2.70158 * p ** 3 + 1.70158 * p ** 2


def fit(img: np.ndarray, w: int, h: int, zoom: float = 1.0, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Crop to fill (cover) a w x h frame and zoom in by `zoom`: for slow pushes (Ken Burns)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih) * zoom
    cw, ch = w / s, h / s
    x = min(max(cx * iw - cw / 2, 0), iw - cw)
    y = min(max(cy * ih - ch / 2, 0), ih - ch)
    m = np.array([[s, 0, -x * s], [0, s, -y * s]], np.float32)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def whip(a: np.ndarray, b: np.ndarray, p: float, direction: str = "left") -> np.ndarray:
    """Whip pan: the two frames are joined and pushed past the camera, with directional blur strongest in the middle."""
    h, w = a.shape[:2]
    e = ease(p)
    k = int(math.sin(math.pi * p) * 0.22 * (w if direction in ("left", "right") else h)) | 1
    if direction in ("left", "right"):
        strip = np.hstack([a, b] if direction == "left" else [b, a])
        x = int(e * w) if direction == "left" else int((1 - e) * w)
        out = strip[:, x:x + w]
        return cv2.blur(out, (k, 1)) if k > 1 else out.copy()
    strip = np.vstack([a, b] if direction == "up" else [b, a])
    y = int(e * h) if direction == "up" else int((1 - e) * h)
    out = strip[y:y + h]
    return cv2.blur(out, (1, k)) if k > 1 else out.copy()


def _radial(img: np.ndarray, amount: float) -> np.ndarray:
    """Zoom blur: average of six progressively enlarged copies."""
    if amount < 0.004:
        return img
    h, w = img.shape[:2]
    acc = img.astype(np.float32)
    for i in range(1, 6):
        s = 1 + amount * i / 5
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
        acc += cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return (acc / 6).astype(np.uint8)


def zoom_through(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """Dive in: the outgoing frame grows and blurs, the incoming one shrinks from large back to rest."""
    h, w = a.shape[:2]
    e = ease(p)
    blur = math.sin(math.pi * p) * 0.35
    za = cv2.warpAffine(a, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 2.2 * e), (w, h), borderMode=cv2.BORDER_REFLECT)
    zb = cv2.warpAffine(b, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 1.4 * (1 - e)), (w, h), borderMode=cv2.BORDER_REFLECT)
    mix = min(1.0, max(0.0, (p - 0.35) / 0.3))
    return _radial(cv2.addWeighted(za, 1 - mix, zb, mix, 0), blur)


def spin(a: np.ndarray, b: np.ndarray, p: float, turns: float = 0.5) -> np.ndarray:
    """Rotation transition: the picture turns and swaps at the midpoint."""
    h, w = a.shape[:2]
    e = ease(p)
    src, ang = (a, e * 360 * turns) if p < 0.5 else (b, (e - 1) * 360 * turns)
    scale = 1 + 0.9 * math.sin(math.pi * e)            # enlarge while turning so corners stay filled
    step = math.sin(math.pi * p) * 9                   # rotational blur: average of copies at nearby angles
    acc = np.zeros((h, w, 3), np.float32)
    for d in (-step, 0, step):
        acc += cv2.warpAffine(src, cv2.getRotationMatrix2D((w / 2, h / 2), -(ang + d), scale), (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return (acc / 3).astype(np.uint8)


def _corner(w: int, h: int, cx: float, cy: float) -> float:
    """Distance from (cx, cy) to the farthest corner: a circle must cover all four corners or it pops at the end."""
    return math.hypot(max(cx, 1 - cx) * w, max(cy, 1 - cy) * h) * 1.05


def iris(a: np.ndarray, b: np.ndarray, p: float, cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """A growing circle opens the next scene (about 0.6 s, accelerating). Center it on a face or product."""
    h, w = a.shape[:2]
    r = min(1.0, max(0.0, p)) ** 3 * _corner(w, h, cx, cy)
    if r < 1:
        return a.copy()
    mask = np.zeros((h, w), np.float32)
    cv2.circle(mask, (int(cx * w), int(cy * h)), int(r), 1.0, -1, cv2.LINE_AA)
    return (a * (1 - mask[..., None]) + b * mask[..., None]).astype(np.uint8)


def flood(a: np.ndarray, b: np.ndarray, p: float, color=(60, 98, 255), cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """A colored circle covers the screen, then recedes to reveal the next scene (0.6-0.8 s). `color` is BGR
    and should differ clearly from both frames."""
    h, w = a.shape[:2]
    p = min(1.0, max(0.0, p))
    src, k = (a, 1 - (1 - p * 2) ** 3) if p < 0.5 else (b, 1 - (p * 2 - 1) ** 3)   # covers fast, full at the midpoint, then recedes
    out = src.copy()
    if k * _corner(w, h, cx, cy) >= 1:
        cv2.circle(out, (int(cx * w), int(cy * h)), int(k * _corner(w, h, cx, cy)), color, -1, cv2.LINE_AA)
    return out


def wipe(a: np.ndarray, b: np.ndarray, p: float, direction: str = "left") -> np.ndarray:
    """A single edge sweeps across and reveals the next scene (0.5 s). Content stays still, unlike `whip`."""
    h, w = a.shape[:2]
    e, out = ease(p), a.copy()
    if direction == "left":
        out[:, :int(e * w)] = b[:, :int(e * w)]
    elif direction == "right":
        out[:, w - int(e * w):] = b[:, w - int(e * w):]
    elif direction == "up":
        out[:int(e * h)] = b[:int(e * h)]
    else:
        out[h - int(e * h):] = b[h - int(e * h):]
    return out


def blur_dissolve(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """Blurs out, swaps at the blurriest moment, sharpens again (0.6 s): a quiet change of time or place."""
    w = a.shape[1]
    mix = min(1.0, max(0.0, (p - 0.35) / 0.3))
    out = cv2.addWeighted(a, 1 - mix, b, mix, 0)
    k = int(math.sin(math.pi * min(1.0, max(0.0, p))) * 0.03 * w) | 1
    return cv2.GaussianBlur(out, (k, k), 0) if k > 1 else out


def glitch(a: np.ndarray, b: np.ndarray, p: float, seed: int = 0) -> np.ndarray:
    """Color split and displaced horizontal bands for a few frames around the cut (0.2 s). Longer is unreadable and tiring."""
    h, w = a.shape[:2]
    src, k = (a if p < 0.5 else b), math.sin(math.pi * min(1.0, max(0.0, p)))
    if k < 0.05:
        return src.copy()
    out, d = src.copy(), max(1, int(k * 0.008 * w))                        # channel shift 4-8 px at 1080 wide
    out[..., 2], out[..., 0] = np.roll(src[..., 2], d, 1), np.roll(src[..., 0], -d, 1)
    rng = np.random.default_rng(seed + int(p * 12))                        # same pattern within one frame
    for _ in range(4):
        y, t = int(rng.integers(0, max(1, h - 4))), int(rng.integers(max(2, h // 40), max(4, h // 12)))
        out[y:y + t] = np.roll(out[y:y + t], int(rng.integers(-3, 4) * k * 0.02 * w), 1)
    return out


def blinds(a: np.ndarray, b: np.ndarray, p: float, n: int = 7) -> np.ndarray:
    """n vertical slats open one after another from the left (0.7 s). Too many slats read as flicker."""
    w, out = a.shape[1], a.copy()
    for i in range(n):
        q = min(1.0, max(0.0, (p - i * 0.5 / n) / 0.5))
        x0, x1 = i * w // n, (i + 1) * w // n
        x = x0 + int((1 - (1 - q) ** 3) * (x1 - x0))
        out[:, x0:x] = b[:, x0:x]
    return out


def leak(a: np.ndarray, b: np.ndarray, p: float, color=(70, 170, 255)) -> np.ndarray:
    """A warm light band sweeps across and the scene swaps at the brightest moment (0.8 s). An overlay on a cut. `color` is BGR."""
    w = a.shape[1]
    src, k = (a if p < 0.5 else b), math.sin(math.pi * min(1.0, max(0.0, p)))
    if k < 1e-3:
        return src.copy()
    x = np.arange(w, dtype=np.float32) / w
    band = np.exp(-((x - (p * 1.4 - 0.2)) ** 2) / 0.08) * k * 1.3          # band travels from off-left to off-right
    add = band[None, :, None] * np.array(color, np.float32)[None, None, :]
    return np.clip(src.astype(np.float32) + add, 0, 255).astype(np.uint8)


def flash(frame: np.ndarray, strength: float) -> np.ndarray:
    """Camera-shutter flash; strength 1 gives a white frame."""
    if strength <= 0:
        return frame
    return cv2.addWeighted(frame, 1 - min(1, strength), np.full_like(frame, 255), min(1, strength), 0)


def paste(frame: np.ndarray, rgba: Image.Image, x: int, y: int) -> None:
    """Alpha-composite a PIL RGBA image onto a BGR frame in place (clipped at the frame edges)."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + rgba.width, w), min(y + rgba.height, h)
    if x0 >= x1 or y0 >= y1:
        return
    src = np.asarray(rgba)[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
    al = src[..., 3:4] / 255
    frame[y0:y1, x0:x1] = (src[..., 2::-1] * al + frame[y0:y1, x0:x1] * (1 - al)).astype(np.uint8)


def letter_sprites(text: str, size: int, font: str | None = None, fill=(255, 244, 214), edge=(46, 36, 28),
                   depth: int = 9) -> list[Image.Image]:
    """One RGBA image per letter for wavy 3D text: filled letter, dark outline and an extrusion stacked
    toward the lower right. `font` is a path to a .ttf/.otf file (None = Pillow's default font)."""
    f = load_font(font, size)
    stroke = max(4, size // 14)
    out = []
    for ch in text:
        if ch == " ":
            out.append(Image.new("RGBA", (size // 3, size), (0, 0, 0, 0)))
            continue
        l, t, r, b = (int(v) for v in f.getbbox(ch, stroke_width=stroke))
        im = Image.new("RGBA", (r - l + depth + 8, b - t + depth + 8), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        for i in range(depth, 0, -1):                 # extrusion: draw the same letter shifted one pixel at a time
            d.text((4 - l + i, 4 - t + i), ch, font=f, fill=edge, stroke_width=stroke, stroke_fill=edge)
        d.text((4 - l, 4 - t), ch, font=f, fill=fill, stroke_width=stroke, stroke_fill=edge)
        out.append(im)
    return out


def wobble_text(frame: np.ndarray, sprites: list[Image.Image], cx: int, y: int, t: float, appear: float = 0.0,
                gap: int = -4) -> None:
    """Draw letters bobbing and tilting out of phase with each other. Letters pop in one by one starting at `appear` seconds."""
    total = sum(s.width for s in sprites) + gap * (len(sprites) - 1)
    x = cx - total // 2
    for i, sp in enumerate(sprites):
        k = out_back((t - appear - i * 0.05) / 0.28)
        if t - appear - i * 0.05 > 0:
            ang = math.sin(t * 5.2 + i * 0.9) * 7
            dy = math.sin(t * 6.4 + i * 0.7) * sp.height * 0.07
            s = sp.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
            if abs(k - 1) > 0.01:
                s = s.resize((max(1, int(s.width * k)), max(1, int(s.height * k))), Image.Resampling.BICUBIC)
            paste(frame, s, x + (sp.width - s.width) // 2, int(y + dy) + (sp.height - s.height) // 2)
        x += sp.width + gap


def squiggle(w: int, h: int, n: int = 260) -> np.ndarray:
    """Points of a hand-drawn-looking wavy line: rises from the bottom, loops around a subject and exits sideways."""
    ts = np.linspace(0, 1, n)
    x = w * (0.5 + 0.44 * np.sin(ts * math.pi * 2.3 + 0.4) * (0.55 + 0.45 * ts))
    y = h * (0.98 - 0.62 * ts + 0.07 * np.sin(ts * math.pi * 5))
    return np.stack([x, y], 1).astype(np.int32)


def draw_on(frame: np.ndarray, pts: np.ndarray, p: float, thick: int = 16, color=(255, 255, 255)) -> None:
    """Line being drawn: only the first fraction `p` of the points is stroked (in place)."""
    n = int(len(pts) * min(1.0, max(0.0, p)))
    if n >= 2:
        cv2.polylines(frame, [pts[:n]], False, color, thick, cv2.LINE_AA)
