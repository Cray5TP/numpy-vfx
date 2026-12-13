"""Transitions that hide a cut with motion: zooms, speed ramps, holes and pieces.

`transitions.py` blends two scenes; here the cut itself is hidden by scaling, speed and cut-out shapes.

Shared rules: continue direction and speed across the cut, use S-curve easing, and apply sub-frame motion blur only
where the motion is fast.

    a, b = Clip.load("A.mp4", 10, 2.0), Clip.load("B.mp4", 0, 2.0)
    for t in frame_times:                      # from -d to +d
        frame = zoom_cut(a, b, t, d)           # t < 0 is the end of A, t >= 0 the start of B

Functions return float32 BGR frames in 0..1. The cut is at t=0 and d is the length (seconds) on each side of it.
`Clip.load` needs `ffmpeg` on PATH; `Clip(frames, fps)` also accepts frames you already have in memory.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

from .motion import EASE, subframe_times

FPS = 30


@dataclass
class Clip:
    """A short in-memory segment (list of BGR uint8 frames). `get(t)` blends the two neighbouring frames so
    fractional times work (needed for speed ramps)."""
    frames: list[np.ndarray]
    fps: float

    @classmethod
    def load(cls, path: str, start: float, dur: float, size: tuple[int, int] = (1280, 720), fps: float = 60) -> "Clip":
        """Decode `dur` seconds from `start` with ffmpeg, cover-cropped to `size` (w, h) at `fps`."""
        w, h = size
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps}"
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(dur), "-i", path, "-vf", vf,
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
        n = len(raw) // (w * h * 3)
        return cls([np.frombuffer(raw, np.uint8, w * h * 3, i * w * h * 3).reshape(h, w, 3) for i in range(n)], fps)

    @property
    def dur(self) -> float:
        return len(self.frames) / self.fps

    def get(self, t: float) -> np.ndarray:
        f = min(max(t * self.fps, 0), len(self.frames) - 1)
        i, a = int(f), f - int(f)
        j = min(i + 1, len(self.frames) - 1)
        if a < 0.02 or i == j:
            return self.frames[i].astype(np.float32) / 255
        return (self.frames[i] * (1 - a) + self.frames[j] * a).astype(np.float32) / 255


def blur_avg(render, t: float, n: int) -> np.ndarray:
    """Render `render(t)` n times inside a 270 degree shutter and average. Raise n only for fast moments."""
    if n <= 1:
        return render(t)
    return sum(render(s) for s in subframe_times(t, 1 / FPS, n)) / n


def pivot_zoom(img: np.ndarray, s: float, pivot=(0.5, 0.5)) -> np.ndarray:
    """Scale by s around a fixed pivot (0..1). Below 1 the edges are filled by mirroring."""
    h, w = img.shape[:2]
    cx, cy = pivot[0] * w, pivot[1] * h
    m = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


# -- zoom cut --------------------------------------------------------------------

def zoom_cut(a: Clip, b: Clip, t: float, d: float = 0.5, s: float = 1.35, pivot_a=(0.5, 0.5), pivot_b=(0.5, 0.5)) -> np.ndarray:
    """A accelerates into the pivot up to scale s at the end; B starts at scale s and eases back to 1.
    With s < 1 it is a zoom-out cut (mirrored edges). The scale matches at the cut, so it reads as one camera move."""
    def scale(tt: float) -> float:
        if tt < 0:
            return 1 + (s - 1) * EASE["in_cubic"](1 + tt / d)
        return s + (1 - s) * EASE["out_cubic"](tt / d)

    def render(tt: float) -> np.ndarray:
        return pivot_zoom(a.get(a.dur + tt) if tt < 0 else b.get(tt), scale(tt), pivot_a if tt < 0 else pivot_b)

    speed = abs(scale(t + 1 / FPS) - scale(t)) / max(scale(t), 0.1)
    return blur_avg(render, t, int(np.clip(speed * 120, 1, 10)))


# -- speed ramp cut ------------------------------------------------------------------

def speed_curve(keys: list[tuple[float, float]], t0: float = 0.0, step: float = 1 / 480):
    """Speed keys [(output time, speed multiplier)] -> source time T(t). Keys are joined with smoothstep, and in
    log space when the ratio is large (100% -> 1000% feels even). Numerically integrated, so keys can be anywhere.
    Returns (output times, source times)."""
    ts = np.linspace(keys[0][0], keys[-1][0], max(2, round((keys[-1][0] - keys[0][0]) / step) + 1))   # ends match the keys exactly
    sp = np.full_like(ts, keys[-1][1])
    for (ta, sa), (tb, sb) in zip(keys, keys[1:]):
        m = (ts >= ta) & (ts <= tb)
        u = (ts[m] - ta) / max(tb - ta, 1e-9)
        e = u * u * (3 - 2 * u)
        sp[m] = sa * (sb / sa) ** e
    return ts, t0 + np.concatenate([[0], np.cumsum((sp[1:] + sp[:-1]) / 2 * step)])


def ramp_cut(a: Clip, b: Clip, t: float, d: float = 0.5, peak: float = 10.0) -> np.ndarray:
    """A speeds up to `peak` times toward its end; B starts at `peak` times and settles to 1x.
    Only the fast stretch gets long motion blur, automatically."""
    if t < 0:
        ts, src = speed_curve([(-d, 1.0), (0.0, peak)])
        src = a.dur - (src[-1] - src)                        # align the source time backwards so the cut lands on A's last frame
        clip = a
    else:
        ts, src = speed_curve([(0.0, peak), (d, 1.0)])
        clip = b

    def T(tt: float) -> float:                               # outside the ramp it continues straight at 1x
        if tt < ts[0]:
            return float(src[0] + tt - ts[0])
        if tt > ts[-1]:
            return float(src[-1] + tt - ts[-1])
        return float(np.interp(tt, ts, src))
    speed = (T(t + 1 / FPS) - T(t)) * FPS
    return blur_avg(lambda tt: clip.get(T(tt)), t, int(np.clip(math.ceil(speed * clip.fps / FPS * 0.75), 1, 14)))


def u_progress(u: float, low: float = 0.08, k: float = 1.4) -> float:
    """Cumulative progress 0..1 of a U-shaped speed over one beat (fast -> nearly stopped -> fast).
    Speed v(u) = low + (1-low)|2u-1|^k. Defaults were tuned by eye against a set of product-edit reels."""
    u = min(max(u, 0.0), 1.0)
    ik = 1 / (2 * (k + 1))
    i = ik * (1 - (1 - 2 * u) ** (k + 1)) if u < 0.5 else ik + ik * (2 * u - 1) ** (k + 1)
    return (low * u + (1 - low) * i) / (low + (1 - low) / (k + 1))


def u_ramp(clip: Clip, t: float, d: float, src0: float = 0.0, src1: float | None = None, low: float = 0.08, k: float = 1.4) -> np.ndarray:
    """Play source seconds src0..src1 over d output seconds (usually one beat) with a U-shaped speed: the subject
    seems to pause in the middle and the cut lands on a fast moment. A 3-4 s slow phone shot squeezed into one
    beat runs ~12x at the ends and ~1x in the middle."""
    src1 = clip.dur if src1 is None else src1
    T = lambda tt: src0 + (src1 - src0) * u_progress(tt / d, low, k)
    speed = (T(t + 1 / FPS) - T(t)) * FPS
    return blur_avg(lambda tt: clip.get(T(tt)), t, int(np.clip(math.ceil(speed * clip.fps / FPS * 0.75), 1, 14)))


# -- into the hole ----------------------------------------------------------------------

def hole_zoom(a: Clip, b: Clip, t: float, d: float = 0.7, center=(0.5, 0.5), radius=(0.1, 0.08), see: float = 0.45) -> np.ndarray:
    """B shows through an elliptical hole in A (a bowl opening, an eye, a screen; center and radius are screen
    fractions). A zooms exponentially into the hole until it fills the screen, then the cut lands on B,
    which settles from 1.06x to 1x."""
    def render(tt: float) -> np.ndarray:
        if tt >= 0:
            return pivot_zoom(b.get(tt), 1 + 0.06 * (1 - EASE["out_cubic"](min(1.0, tt / d))))
        A = a.get(a.dur + tt)
        h, w = A.shape[:2]
        k_end = 1.25 * max(1 / radius[0], 1 / radius[1])                  # scale at which the hole comfortably covers the screen
        p = min(1.0, max(0.0, 1 + tt / d))                                # 0 before the transition: only a hint of B in the hole
        k = math.exp(math.log(k_end) * EASE["in_cubic"](p))               # exponential zoom looks like constant approach speed
        zoomed = pivot_zoom(A, k, center)
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (round(center[0] * w), round(center[1] * h)), (round(radius[0] * w * k), round(radius[1] * h * k)), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 2 + 6 * p)[..., None]
        inside = pivot_zoom(b.get(0.0), 0.55 + 0.51 * EASE["in_cubic"](p))  # ends at 1.06x = B's starting scale
        mix = see + (1 - see) * EASE["in_quad"](p)
        return zoomed * (1 - mask * mix) + inside * mask * mix

    n = 1 if t >= 0.15 or t < -0.75 * d else 8
    return blur_avg(render, t, n)


# -- jigsaw ---------------------------------------------------------------------------------

def _cells(h: int, w: int, n: int, seed: int) -> np.ndarray:
    """Voronoi piece-index map: looks hand-cut compared with a regular grid."""
    rng = np.random.default_rng(seed)
    cols = max(1, round(math.sqrt(n * w / h)))
    rows = max(1, math.ceil(n / cols))
    pts = [((c + 0.5 + rng.uniform(-0.3, 0.3)) / cols, (r + 0.5 + rng.uniform(-0.3, 0.3)) / rows) for r in range(rows) for c in range(cols)]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)                       # full size: upscaling a small map gives stair-stepped edges
    d = np.stack([(xx / w - px) ** 2 * (w / h) ** 2 + (yy / h - py) ** 2 for px, py in pts])
    return d.argmin(0).astype(np.uint8)


def jigsaw(a: Clip, b: Clip, t: float, d: float = 1.0, n: int = 7, seed: int = 4, gap: int = 4) -> np.ndarray:
    """Pieces of B fly in one by one from off-screen over A's last frame, overshoot 4% and lock together,
    with a thin dark gap along the piece borders."""
    A = a.get(a.dur - 1 / a.fps)
    h, w = A.shape[:2]
    cells = _cells(h, w, n, seed)
    ids = np.unique(cells)
    order = np.random.default_rng(seed).permutation(len(ids))
    dirs = [(0, 1), (-1, 0), (1, 0), (0, -1)]
    edge = cv2.dilate((cv2.Laplacian(cells.astype(np.float32), cv2.CV_32F) != 0).astype(np.uint8), np.ones((gap, gap), np.uint8)).astype(np.float32)

    def render(tt: float) -> np.ndarray:
        if tt >= d:
            return b.get(tt - d)
        if tt < 0:
            return a.get(a.dur - 1 / a.fps + tt)                          # before the transition A just keeps playing
        B = b.get(0.0)
        out = A.copy()
        each = d / (len(ids) + 1.5)
        for k, cid in enumerate(ids):
            u = min(1.0, max(0.0, (tt - order[k] * each) / (2.5 * each)))
            if u <= 0:
                continue
            dx, dy = dirs[(order[k] + seed) % 4]
            off = 1 - EASE["out_back"](u) if u < 1 else 0.0
            m = np.float32([[1, 0, dx * off * w], [0, 1, dy * off * h]])
            piece = cv2.GaussianBlur((cells == cid).astype(np.float32), (0, 0), 0.8) * (1 - edge * (u < 1))   # slightly soft borders
            pm = cv2.warpAffine(piece, m, (w, h))[..., None]
            out = out * (1 - pm) + cv2.warpAffine(B, m, (w, h)) * pm
        return out * (1 - 0.35 * edge[..., None] * (tt < d - 0.05))

    return blur_avg(render, t, 1 if t >= d or t < 0 else 6)
