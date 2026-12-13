"""Anime-style compositing ("satsuei"): add light, shadow and atmosphere on top of finished background and character art.

    from npvfx.anime_composite import composite
    out = composite(background_bgr_uint8, character_bgra_uint8, at=(0.5, 1.0), height=0.8, look="sunset")

Blend modes follow public write-ups: diffusion = a blurred copy combined with "lighten", para = a multiply gradient,
light = screen / add. No reference numbers exist, so the constants are starting values tuned by eye; edit LOOKS and
the module constants per scene. All lengths are fractions of the frame height, so resolution does not change the look.
Functions work on 0..1 float BGR unless noted.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# A look is a lighting setup for a time of day / weather. light = where light comes from (x, y in 0..1) and its color (tint),
# para = shadow color on the opposite side, low / high = colors tinted into darks / brights, mix = their strength,
# sat = saturation, expo = brightness (roughly stops, +-)
LOOKS = {
    "noon":   dict(light=(0.85, 0.00), tint="#FFF6DC", para="#3F5F9A", low="#4A6FA8", high="#FFF3D6", mix=0.22, sat=1.08, expo=0.00),
    "sunset": dict(light=(0.10, 0.30), tint="#FFB36B", para="#4B2F6E", low="#4B3A7C", high="#FFC58A", mix=0.50, sat=1.05, expo=-0.03),
    "dawn":   dict(light=(0.50, 0.55), tint="#FFD9C2", para="#5B6FA8", low="#56609A", high="#FFE3D0", mix=0.40, sat=0.95, expo=0.02),
    "night":  dict(light=(0.78, 0.08), tint="#9DB8FF", para="#0C1434", low="#1B2A5C", high="#B8C8FF", mix=0.55, sat=0.90, expo=-0.14),
    "rain":   dict(light=(0.50, 0.00), tint="#C9D6E6", para="#27323F", low="#2F3F52", high="#D5DEE8", mix=0.45, sat=0.72, expo=-0.06),
}
DIFFUSION = (0.012, 0.45)          # (blur, amount): bright areas bleed so the air looks humid
BLOOM = (0.78, 0.035, 0.55)        # (brightness threshold, blur, amount): only areas above the threshold glow
PARA = (0.65, 0.42)                # (how much of the frame it covers, amount)
INCIDENT = (0.75, 0.38)            # (radius, amount): off-screen light spilling in
RIM = (0.006, 0.75)                # (thickness, amount): outline on the light side
WRAP = (0.012, 0.45)               # (width, amount): background light wrapping onto the character edge
GROUND = (0.22, 0.012, 0.45)       # (squash ratio, blur, amount): shadow under the feet
RAYS = (0.70, 0.9, 48)             # (brightness threshold, length factor, number of overlaps): light shafts
HALATION = (0.80, 0.02, "#FF6A3A")  # (brightness threshold, blur, bleed color): red glow around strong highlights, as on film
FINISH = dict(ca=0.0012, vignette=0.22, grain=0.018)


def bgr(hex_: str) -> np.ndarray:
    """'#RRGGBB' -> float BGR 0..1."""
    return np.array([int(hex_[i:i + 2], 16) for i in (5, 3, 1)], np.float32) / 255


def blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur; large sigmas are computed on a 4x smaller copy (visually identical, several times faster)."""
    if sigma_px < 0.3:
        return img
    if sigma_px < 8:
        out = cv2.GaussianBlur(img, (0, 0), sigma_px)
    else:
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma_px / 4), (w, h), interpolation=cv2.INTER_LINEAR)
    return out if out.ndim == img.ndim else out[..., None]   # OpenCV drops the last axis of single-channel images


def screen(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1 - (1 - a) * (1 - np.clip(b, 0, 1))


def soft_light(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (1 - 2 * b) * a * a + 2 * b * a            # Pegtop formula: no kinks, so no banding


def luma(img: np.ndarray) -> np.ndarray:
    """Rec.601 luma of a BGR image, shape (h, w, 1)."""
    return (img @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]


def falloff(h: int, w: int, at: tuple[float, float], radius: float) -> np.ndarray:
    """(h, w, 1) map that is 1 at `at` and falls smoothly to 0 at distance height * radius."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(x - at[0] * w, y - at[1] * h) / (radius * h)
    return (np.clip(1 - d, 0, 1) ** 2)[..., None]


def diffusion(img: np.ndarray, sigma: float = DIFFUSION[0], amount: float = DIFFUSION[1]) -> np.ndarray:
    """Diffusion filter: a blurred copy combined with 'lighten'. No pixel gets darker."""
    return img + (np.maximum(img, blur(img, sigma * img.shape[0])) - img) * amount


def bloom(img: np.ndarray, threshold: float = BLOOM[0], sigma: float = BLOOM[1], amount: float = BLOOM[2]) -> np.ndarray:
    lit = img * np.clip((luma(img) - threshold) / (1 - threshold), 0, 1)
    return screen(img, blur(lit, sigma * img.shape[0]) * amount)


def para(img: np.ndarray, color: str, light: tuple[float, float], reach: float = PARA[0], amount: float = PARA[1]) -> np.ndarray:
    """The "para" gradient: a multiply gradient coming from the side opposite the light, sinking one side of the frame for depth."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = 0.5 - light[0], 0.5 - light[1]
    n = np.hypot(dx, dy) or 1.0
    along = ((x / w - 0.5) * dx + (y / h - 0.5) * dy) / n + 0.5          # 0 = light side, 1 = far side
    ramp = (np.clip((along - (1 - reach)) / reach, 0, 1) ** 1.5)[..., None]
    return img * (1 - (1 - bgr(color)) * ramp * amount)


def incident(img: np.ndarray, at: tuple[float, float], color: str, radius: float = INCIDENT[0], amount: float = INCIDENT[1]) -> np.ndarray:
    """Incident light: a wide screen-blended glow spreading from the light position."""
    return screen(img, falloff(*img.shape[:2], at, radius) * bgr(color) * amount)


def god_rays(img: np.ndarray, light: tuple[float, float], block: np.ndarray | None = None, amount: float = 0.5, color: str = "#FFFFFF",
             threshold: float = RAYS[0], length: float = RAYS[1], n: int = RAYS[2]) -> np.ndarray:
    """Light shafts: take the bright areas minus the occluder (`block`, e.g. character alpha), then stack copies scaled
    progressively around the light position. Where the occluder blocks light the shafts break, leaving shadow
    streaks (same idea as radial sampling in 3D post-processing)."""
    h, w = img.shape[:2]
    sw, sh = max(1, round(w * 270 / h)), 270                              # shafts are soft anyway, so compute small
    src = np.clip((luma(img) - threshold) / (1 - threshold), 0, 1)
    if block is not None:
        src = src * (1 - block)
    src = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    lx, ly = light[0] * sw, light[1] * sh
    acc, total = np.zeros((sh, sw), np.float32), 0.0
    for i in range(n):
        k, weight = 1 + length * i / n, (1 - i / n) ** 2                  # fainter the farther they reach
        acc += cv2.warpAffine(src, np.float32([[k, 0, (1 - k) * lx], [0, k, (1 - k) * ly]]), (sw, sh)) * weight
        total += weight
    rays = cv2.resize(acc / total, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return screen(img, rays * amount * 3 * bgr(color))


def halation(img: np.ndarray, amount: float = 0.3, threshold: float = HALATION[0], sigma: float = HALATION[1], color: str = HALATION[2]) -> np.ndarray:
    """Halation: red light bleeding around very bright areas (narrower than bloom and colored)."""
    hot = np.clip((luma(img) - threshold) / (1 - threshold), 0, 1) * img
    return screen(img, blur(hot, sigma * img.shape[0]) * bgr(color) * amount)


def grade(img: np.ndarray, low: str, high: str, mix: float, sat: float = 1.0, expo: float = 0.0) -> np.ndarray:
    """Tint darks and brights with different colors via soft light (time-of-day color); saturation and exposure too."""
    l = luma(img)
    out = img + (soft_light(img, bgr(low) * (1 - l) + bgr(high) * l) - img) * mix
    g = luma(out)
    return np.clip((g + (out - g) * sat) * (2 ** expo), 0, 1)


def _warp(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = cv2.warpAffine(a, m, (a.shape[1], a.shape[0]))
    return out if out.ndim == a.ndim else out[..., None]


def rim(alpha: np.ndarray, light: tuple[float, float], width: float = RIM[0]) -> np.ndarray:
    """Rim map keeping only the light-side outline: the band the alpha leaves uncovered when shifted away from the light."""
    h = alpha.shape[0]
    dx, dy = light[0] - 0.5, light[1] - 0.5
    n = np.hypot(dx, dy) or 1.0
    step = width * h * 2
    edge = np.clip(alpha - _warp(alpha, np.float32([[1, 0, -dx / n * step], [0, 1, -dy / n * step]])), 0, 1)
    return blur(edge, width * h * 0.5) * alpha        # leaking outside the outline would look like a cut-out fringe


def ground_shadow(alpha: np.ndarray, light: tuple[float, float], squash: float = GROUND[0], soft: float = GROUND[1]) -> np.ndarray:
    """Shadow under the feet: flip the alpha around the foot line, squash it and lean it away from the light."""
    ys = np.where(alpha[..., 0].max(axis=1) > 0.05)[0]
    if not len(ys):
        return np.zeros_like(alpha)
    foot = float(ys[-1])
    lean = (0.5 - light[0]) * 1.2                      # light on the left -> shadow falls to the right
    # shadow (x', y') <- source (x, y):  y' = foot + (foot - y) * squash ,  x' = x + (foot - y) * lean
    m = np.float32([[1, -lean, lean * foot], [0, -squash, foot * (1 + squash)]])
    return blur(_warp(alpha, m), soft * alpha.shape[0])


def reflection(c: np.ndarray, a: np.ndarray, fade: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Reflection in water or a wet floor: flipped around the foot line, fading with distance, slightly blurred. -> (color, alpha)"""
    ys = np.where(a[..., 0].max(axis=1) > 0.05)[0]
    if not len(ys):
        return c, np.zeros_like(a)
    h, foot = a.shape[0], float(ys[-1])
    m = np.float32([[1, 0, 0], [0, -1, 2 * foot]])
    depth = np.clip((np.arange(h, dtype=np.float32) - foot) / (fade * h), 0, 1)[:, None, None]
    return blur(_warp(c, m), 0.003 * h), blur(_warp(a, m), 0.003 * h) * (1 - depth) ** 1.5


def place(char: np.ndarray, size: tuple[int, int], at: tuple[float, float], height: float) -> tuple[np.ndarray, np.ndarray]:
    """Put a BGRA uint8 character on an (h, w) canvas. at = foot center (0..1), height = fraction of the frame height.
    -> (color 0..1, alpha 0..1)"""
    h, w = size
    k = height * h / char.shape[0]
    c = cv2.resize(char, (max(1, round(char.shape[1] * k)), max(1, round(char.shape[0] * k))),
                   interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LANCZOS4)
    m = np.float32([[1, 0, at[0] * w - c.shape[1] / 2], [0, 1, at[1] * h - c.shape[0]]])
    c = cv2.warpAffine(c, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(np.float32) / 255
    return c[..., :3], c[..., 3:]


def finish(img: np.ndarray, ca: float, vignette: float, grain: float, seed: int = 0) -> np.ndarray:
    """Final touches: chromatic aberration (red slightly larger, blue slightly smaller), vignette and luma-only film grain (fixed seed)."""
    h, w = img.shape[:2]
    if ca:
        zoom = lambda ch, k: cv2.warpAffine(ch, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + k), (w, h), borderMode=cv2.BORDER_REFLECT)
        img = np.dstack([zoom(img[..., 0], -ca), img[..., 1], zoom(img[..., 2], ca)])
    if vignette:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2) * 2
        img = img * (1 - vignette * np.clip(r2, 0, 1) ** 1.2)[..., None]
    if grain:
        noise = np.random.default_rng(seed).normal(0, grain, (h, w, 1)).astype(np.float32)
        img = img + blur(noise, 0.6) * (0.35 + 0.65 * (1 - luma(img)))   # more visible in the darks
    return np.clip(img, 0, 1)


def composite(bg: np.ndarray, char: np.ndarray | None = None, at: tuple[float, float] = (0.5, 1.0), height: float = 0.85,
              look: str = "noon", seed: int = 0, reflect: float = 0.0, rays: float = 0.0, halo: float = 0.0, ground: float = GROUND[2]) -> np.ndarray:
    """Background (BGR uint8) + optional character (BGRA uint8) -> one finished frame (BGR uint8).
    reflect > 0 adds a reflection under the feet with that strength (water, wet floor). rays > 0 adds light shafts
    (the character occludes them), halo > 0 adds halation. ground = foot shadow strength (use 0 if a 3D-rendered
    shadow is already in the background).
    Order: blend the character in (color match, reflection, foot shadow, paste, rim light, light wrap), then para,
    incident light, light shafts, time-of-day color, diffusion, bloom, halation, finish."""
    L = LOOKS[look]
    out = bg.astype(np.float32) / 255
    h = out.shape[0]
    a = None
    if char is not None:
        c, a = place(char, out.shape[:2], at, height)
        a = np.clip((blur(a, 0.0012 * h) - 0.5) * 2.2 + 0.25, 0, 1) * a      # shave a layer off the light fringe of a cut-out
        mood = blur(out, 0.08 * h)
        c = c + (soft_light(c, mood) - c) * 0.35                                   # pick up a little of the background color
        if reflect:
            rc, ra = reflection(c, a)
            out = out * (1 - ra * reflect) + rc * ra * reflect
        out = out * (1 - ground_shadow(a, L["light"]) * ground * (1 - bgr(L["para"])))
        out = out * (1 - a) + c * a
        out = screen(out, rim(a, L["light"]) * bgr(L["tint"]) * RIM[1])
        band = np.clip(blur(a, WRAP[0] * h * 0.25) - blur(a, WRAP[0] * h), 0, 1)   # band just inside the outline
        out = screen(out, mood * band * WRAP[1])
    out = para(out, L["para"], L["light"])
    out = incident(out, L["light"], L["tint"])
    if rays:
        out = god_rays(out, L["light"], a, rays, L["tint"])
    out = grade(out, L["low"], L["high"], L["mix"], L["sat"], L["expo"])
    out = bloom(diffusion(out))
    if halo:
        out = halation(out, halo)
    out = finish(out, seed=seed, **FINISH)
    return (out * 255 + 0.5).astype(np.uint8)


def read(path: str, alpha: bool = False) -> np.ndarray:
    """Read an image as BGR uint8 (BGRA with alpha=True). Works with non-ASCII paths."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED if alpha else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    if alpha and (img.ndim != 3 or img.shape[2] != 4):
        raise ValueError(f"not a PNG with an alpha channel: {path}")
    return img


def write(path: str, img: np.ndarray) -> None:
    """Write an image; the format comes from the file extension. Creates parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(Path(path).suffix, img)[1].tofile(path)


def sheet(bg: np.ndarray, char: np.ndarray | None, at: tuple[float, float], height: float, width: int = 640) -> np.ndarray:
    """Contact sheet for choosing: the plain paste plus every look side by side."""
    small = cv2.resize(bg, (width, round(bg.shape[0] * width / bg.shape[1])), interpolation=cv2.INTER_AREA)
    plain = small.astype(np.float32) / 255
    if char is not None:
        c, a = place(char, small.shape[:2], at, height)
        plain = plain * (1 - a) + c * a
    cells = [("plain", (plain * 255).astype(np.uint8))] + [(name, composite(small, char, at, height, name)) for name in LOOKS]
    for name, cell in cells:
        cv2.putText(cell, name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([c for _, c in cells])
