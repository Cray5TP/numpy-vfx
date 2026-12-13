"""Motion math: easing curves, springs, keyframes, timing and camera-shake helpers.

Everything is a pure function of time ``t`` (seconds), so any frame can be computed on its own
(pausing, rewinding and motion blur all work). Only the standard library is used.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Sequence

Ease = Callable[[float], float]


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def lerp(a: float, b: float, p: float) -> float:
    return a + (b - a) * p


# -- easing ------------------------------------------------------------------

def bezier(x1: float, y1: float, x2: float, y2: float) -> Ease:
    """Same curve as CSS cubic-bezier. May leave the 0..1 range (back-style curves)."""
    cx, cy = 3 * x1, 3 * y1
    bx, by = 3 * (x2 - x1) - cx, 3 * (y2 - y1) - cy
    ax, ay = 1 - cx - bx, 1 - cy - by

    def f(x: float) -> float:
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lo, hi, u = 0.0, 1.0, x
        for _ in range(40):                       # x(u) is monotonic, so bisection is enough
            u = (lo + hi) / 2
            if ((ax * u + bx) * u + cx) * u < x:
                lo = u
            else:
                hi = u
        return ((ay * u + by) * u + cy) * u

    return f


def back(s: float = 1.70158) -> Ease:
    """Overshoot-and-settle entrance. Larger s overshoots more (1.7 for pop-in text, 2.2 for a paper-cutout feel)."""
    return lambda x: 1 + (s + 1) * (clamp(x) - 1) ** 3 + s * (clamp(x) - 1) ** 2


def steps(n: int) -> Ease:
    """Quantize into n discrete steps (posterize in time)."""
    return lambda x: min(1.0, math.floor(clamp(x) * n + 1e-9) / max(1, n - 1))


def _bounce(x: float) -> float:
    n, d = 7.5625, 2.75
    if x < 1 / d:
        return n * x * x
    if x < 2 / d:
        x -= 1.5 / d
        return n * x * x + 0.75
    if x < 2.5 / d:
        x -= 2.25 / d
        return n * x * x + 0.9375
    x -= 2.625 / d
    return n * x * x + 0.984375


def _elastic(x: float) -> float:
    return 0.0 if x <= 0 else 1.0 if x >= 1 else 2 ** (-10 * x) * math.sin((x * 10 - 0.75) * math.tau / 3) + 1


EASE: dict[str, Ease] = {
    "linear": lambda x: clamp(x),
    "in_quad": lambda x: clamp(x) ** 2,                                   # falling (gravity)
    "out_quad": lambda x: 1 - (1 - clamp(x)) ** 2,
    "in_cubic": lambda x: clamp(x) ** 3,                                  # exits
    "out_cubic": lambda x: 1 - (1 - clamp(x)) ** 3,                       # default for entrances
    "in_out_cubic": lambda x: 4 * clamp(x) ** 3 if x < 0.5 else 1 - (-2 * clamp(x) + 2) ** 3 / 2,   # on-screen moves
    "out_quart": lambda x: 1 - (1 - clamp(x)) ** 4,
    "out_quint": bezier(0.22, 1, 0.36, 1),                                # long entrance (~0.7 s)
    "in_out_sine": lambda x: -(math.cos(math.pi * clamp(x)) - 1) / 2,     # ping-pong / breathing loops
    "out_expo": bezier(0.16, 1, 0.3, 1),                                  # arrives fast, settles slowly
    "in_expo": bezier(0.7, 0, 0.84, 0),                                   # accelerating exit
    "in_out": bezier(0.65, 0, 0.35, 1),
    "house": bezier(0.83, 0, 0.17, 1),                                    # nearly still at both ends
    "whip": bezier(0.9, 0, 0.1, 1),                                       # almost all motion in the middle frames
    "glide": bezier(0.4, 0, 0.2, 1),                                      # calm move near readable text
    "out_back": bezier(0.34, 1.56, 0.64, 1),                              # ~10% overshoot
    "in_back": bezier(0.36, 0, 0.66, -0.56),                              # pulls back before leaving
    "in_out_back": bezier(0.68, -0.6, 0.32, 1.6),
    "elastic": _elastic,                                                  # wobbly; avoid for text and buttons
    "bounce": lambda x: _bounce(clamp(x)),                                # only for falls that hit a floor
}


# -- springs (closed form: any t can be evaluated without stepping) ------------

def spring(t: float, k: float = 170, c: float = 26, m: float = 1) -> float:
    """Spring going 0 -> 1. k stiffness, c damping, m mass, t seconds since the start."""
    if t <= 0:
        return 0.0
    w0, z = math.sqrt(k / m), c / (2 * math.sqrt(k * m))
    if z < 1:
        wd = w0 * math.sqrt(1 - z * z)
        return 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + (z * w0 / wd) * math.sin(wd * t))
    if abs(z - 1) < 1e-6:
        return 1 - math.exp(-w0 * t) * (1 + w0 * t)
    s = math.sqrt(z * z - 1)
    r1, r2 = -w0 * (z - s), -w0 * (z + s)
    return 1 - (r2 * math.exp(r1 * t) - r1 * math.exp(r2 * t)) / (r2 - r1)


# name: (k, c, m). Comments: overshoot %, time to settle within 1%.
SPRING: dict[str, tuple[float, float, float]] = {
    "snap": (180, 13, 0.6),       # 8% / 0.37 s: small things (badges, icons, pop-in captions)
    "bounce": (150, 9, 0.8),      # 24% / 0.82 s: playful emphasis
    "smooth": (120, 26, 1),       # 0% / 0.83 s: glides without overshoot (cards, panels)
    "heavy": (80, 16, 1.6),       # 4% / 0.93 s: big text slamming down
    "modal": (280, 28, 1),        # 1% / 0.26 s: opening a window
    "wobbly": (180, 12, 1),       # 21% / 0.65 s: jelly (never for text that must be read)
    "critical": (300, 34.64, 1),  # 0% / 0.38 s: fastest without overshoot
}


def spring_stats(k: float, c: float, m: float = 1) -> tuple[float, float]:
    """(overshoot %, settle time in seconds) - check numbers when picking new spring values."""
    peak, settle = 0.0, 0.0
    for i in range(1, 601):
        t = i / 200
        v = spring(t, k, c, m)
        peak = max(peak, v)
        if abs(v - 1) > 0.01:
            settle = t
    return max(0.0, (peak - 1) * 100), settle


def track(t: float, keys: Sequence[tuple[float, float]], k: float = 170, c: float = 26, m: float = 1) -> float:
    """A value whose target changes several times: one spring is added per change. keys = [(time, target), ...].
    Velocity stays continuous when the target changes mid-move (camera follow, counters, bars)."""
    v = keys[0][1]
    for (_, a), (t1, b) in zip(keys, keys[1:]):
        v += (b - a) * spring(t - t1, k, c, m)
    return v


# -- segments and keyframes ------------------------------------------------------

def seg(t: float, a: float, b: float, ease: Ease = EASE["out_cubic"]) -> float:
    """Eased progress (0..1) of t passing through the range a..b."""
    return ease(clamp((t - a) / max(b - a, 1e-9)))


def kf(t: float, keys: Sequence[tuple[float, float]], ease: Ease = EASE["in_out"]) -> float:
    """Interpolate between keys = [(time, value), ...] with an easing curve."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t < t1:
            return lerp(v0, v1, ease((t - t0) / (t1 - t0)))
    return keys[-1][1]


# -- timing ----------------------------------------------------------------------

def stagger(i: int, n: int, each: float = 0.03, origin: str = "start", seed: int = 0) -> float:
    """Start delay (seconds) of item i out of n. origin: start (reading order), center (middle first),
    edges (both ends first), random (fixed by seed). Keep the whole thing (each * n) under ~0.5 s."""
    mid = (n - 1) / 2
    if origin == "center":
        return abs(i - mid) * each
    if origin == "edges":
        return (mid - abs(i - mid)) * each
    if origin == "random":
        order = list(range(n))
        random.Random(seed).shuffle(order)
        return order[i] * each
    return i * each


def jitter(i: int, seed: int = 0, amount: float = 1.0) -> float:
    """Fixed pseudo-random value in -amount..+amount for item i. Scatter start times by +-1-2 frames
    and sizes by +-2-4% to remove the machine look."""
    return (random.Random(seed * 7919 + i).random() * 2 - 1) * amount


def read_hold(text: str) -> float:
    """Minimum seconds to keep text fully visible so it can be read: 12 Hangul characters per second,
    17 characters per second for everything else, never below 0.7 s."""
    chars = [ch for ch in text if not ch.isspace()]
    hangul = sum("\uac00" <= ch <= "\ud7a3" for ch in chars)
    return max(0.7, 0.25 + hangul / 12 + (len(chars) - hangul) / 17)


def duration_for(distance_px: float) -> float:
    """Move duration in seconds for a distance, proportional to its square root (200 px -> 0.3 s, 800 px -> 0.6 s)."""
    return 0.3 * math.sqrt(max(distance_px, 1) / 200)


def beat_frame(i: int, bpm: float, fps: float = 30, offset: float = 0.0) -> int:
    """Frame number of beat i. Rounds the accumulated time, not the beat length, so beats do not drift
    (120 BPM at 30 fps = every 15 frames). Use big moves on downbeats and small changes on every beat."""
    return math.floor((offset + i * 60 / bpm) * fps + 0.5)             # round() goes to even on exact .5


def pulse(t: float, bpm: float, offset: float = 0.0, k: float = 6) -> float:
    """Starts at 1 on every beat and decays - multiply into flashes, bounces and glows."""
    return math.exp(-(((t - offset) * bpm / 60) % 1) * k)


def on_twos(t: float, fps: float = 24, hold: int = 2) -> float:
    """Hand-drawn feel: the time of the drawing held for `hold` frames (2 = 12 drawings/s, 3 = 8). Leave camera moves alone."""
    return math.floor(t * fps / hold + 1e-6) * hold / fps


# -- camera and impacts ------------------------------------------------------------

def punch(t: float, hits: Sequence[float], amount: float = 0.03, tau: float = 0.11) -> float:
    """Scale (1.0 = rest) that pops up on each hit time and relaxes back. Up to 0.07 after a drop."""
    return 1 + sum(amount * math.exp(-(t - h) / tau) for h in hits if t >= h)


def shake(t: float, t0: float, amp: float = 12, decay: float = 9) -> tuple[float, float]:
    """Impact shake (dx, dy in pixels): largest at the hit and gone within ~0.45 s (exp(-9 t))."""
    d = t - t0
    if d < 0 or d > 0.6:
        return 0.0, 0.0
    k = amp * math.exp(-decay * d)
    return k * math.sin(d * 97 + t0), k * 0.8 * math.cos(d * 83 + 3 * t0)


def handheld(t: float, amp: float = 3) -> tuple[float, float]:
    """Slow hand-held camera drift: sum of three sines with different periods (1.7, 2.9, 4.3 s). Avoid on text-heavy shots."""
    x = sum(math.sin(math.tau * t / p + i) for i, p in enumerate((1.7, 2.9, 4.3))) / 3
    y = sum(math.sin(math.tau * t / p + i * 2.1) for i, p in enumerate((2.3, 3.1, 4.7))) / 3
    return amp * x, amp * y


def expo_zoom(p: float, s0: float, s1: float) -> float:
    """For big zooms (2x and up) interpolate the scale in log space; a linear ramp seems to rush at the end."""
    return s0 * (s1 / s0) ** clamp(p)


def squash(sy: float) -> tuple[float, float]:
    """Volume-preserving squash (x scale, y scale): 0.75 on landing, 1.2 in the air. Use for 2-4 frames only."""
    return 1 / sy, sy


def subframe_times(t: float, dt: float, n: int = 8, shutter: float = 0.75) -> list[float]:
    """Times for motion blur: n samples between t - shutter*dt and t, to be rendered and averaged
    (shutter 0.75 = a 270 degree shutter). Use only on fast stretches."""
    return [t - shutter * dt * (1 - (i + 1) / n) for i in range(n)]


# -- common entrances (return values only; multiply into scale / offset / opacity yourself) ----

def pop(t: float, t0: float, dur: float = 0.15) -> tuple[float, float]:
    """Pop-in caption (scale, opacity): 0.6 -> 1 with back(1.7) when the word starts. Two or three words at a time."""
    d = t - t0
    return (0.0, 0.0) if d < 0 else (lerp(0.6, 1, back(1.7)(d / max(dur, 1e-9))), clamp(d / 0.06))


def slam(t: float, t0: float, start: float = 3.0) -> float:
    """Scale of an emphasis word dropping from large onto the screen (heavy spring). One word per scene; add a 2-4 frame shake on landing."""
    return start - (start - 1) * spring(t - t0, *SPRING["heavy"])


def rise(t: float, t0: float, dist: float = 24, dur: float = 0.6) -> tuple[float, float]:
    """Quiet entrance (pixels still to rise, opacity): rises 12-32 px while fading in; both finish on the same frame."""
    e = seg(t, t0, t0 + dur)
    return dist * (1 - e), e


GHOST_TRAVEL = (360, 120, 60, 25, 12)   # travel distance (px) of words arriving in turn: first from far, later ones shorter (0.33 s each, out_expo)
