"""2D relighting: derive a height / depth map from flat art and imitate what a 3D renderer does
(normals, directional shading, cast shadows, ambient occlusion, atmospheric perspective, depth of field).

Where height comes from:
  background = a depth map you supply (grayscale PNG, brighter = nearer, e.g. from a monocular depth model);
  character  = the cut-out alpha inflated into a rounded bump (works better than depth models on flat-colored art).
Light position and color come from `anime_composite.LOOKS`, so shading matches the compositing step.
Functions work on 0..1 floats unless noted. If the source art already has painted shadows they get doubled:
lower SHADE / CAST / AO.
"""
from __future__ import annotations

import cv2
import numpy as np

from .anime_composite import LOOKS, bgr, blur, composite, place

SHADOW3D = 0.55                   # strength of an externally computed (e.g. 3D-rendered) character shadow
INFLATE = 0.05                    # radius used to inflate the character (fraction of frame height); larger = rounder
SHADE = (0.45, 0.06, 0.30)        # (light/dark threshold 0..1, edge softness, strength): anime-style single-tone shadow
CAST = (0.10, 0.9, 0.012, 0.30)   # (shadow length, light slope, edge blur, strength)
AO = (0.02, 3.0, 0.30)            # (radius, sensitivity, strength): crevices and contact areas are darker
FOG = (2.0, 0.92, 0.30)           # (distance curve, depth treated as sky, strength): far things take on air color
DOF = (0.0035, 0.15)              # (blur at the farthest point as fraction of height, sharp depth range): strong values smear the art
LIGHT = dict(rays=0.22, halo=0.3)  # default light-shaft / halation strength passed to the compositing step


def inflate(alpha: np.ndarray, radius: float = INFLATE) -> np.ndarray:
    """Cut-out alpha -> rounded height 0..1: 0 at the edge, 1 one radius inside (circular cross-section)."""
    r = max(radius * alpha.shape[0], 1.0)
    d = cv2.distanceTransform((alpha[..., 0] > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip(d / r, 0, 1)
    return blur(np.sqrt(1 - (1 - t) ** 2)[..., None], r * 0.15)


def normals(height: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Height -> normals (x right, y down, z toward the viewer). Flat areas give (0, 0, 1)."""
    h = height[..., 0] * height.shape[0] * strength
    n = np.dstack([-cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, -cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def light3(light: tuple[float, float], z: float = 0.6) -> np.ndarray:
    """On-screen light position (0..1) -> 3D unit direction from the frame center toward the light."""
    v = np.float32([light[0] - 0.5, light[1] - 0.5, z])
    return v / np.linalg.norm(v)


def shade(n: np.ndarray, light: tuple[float, float], edge: float = SHADE[0], soft: float = SHADE[1]) -> np.ndarray:
    """Normals + light -> brightness map (1 = lit, 0 = shadow) with a crisp anime-style single step."""
    lambert = (n @ light3(light)) * 0.5 + 0.5
    return np.clip((lambert - edge) / max(soft, 1e-4) + 0.5, 0, 1)[..., None]


def cast_shadow(height: np.ndarray, light: tuple[float, float], length: float = CAST[0], slope: float = CAST[1],
                soft: float = CAST[2], steps: int = 32) -> np.ndarray:
    """Cast shadow (0..1): from each point walk toward the light and shade it if anything rises above the ray
    (ray marching over a height map)."""
    h, w = height.shape[:2]
    dx, dy = light[0] - 0.5, light[1] - 0.5
    k = np.hypot(dx, dy) or 1.0
    out = np.zeros((h, w), np.float32)
    # shortcut: one parallel light for the whole frame and 32 steps, so long shadows of thin objects can break up; raise `steps` if needed
    for i in range(1, steps + 1):
        far = length * i / steps                                         # distance walked toward the light (fraction of height)
        m = np.float32([[1, 0, -dx / k * far * h], [0, 1, -dy / k * far * h]])
        toward = cv2.warpAffine(height[..., 0], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out = np.maximum(out, toward - height[..., 0] - far * slope)
    return blur(np.clip(out * 12, 0, 1)[..., None], soft * h)


def ambient(height: np.ndarray, radius: float = AO[0], gain: float = AO[1]) -> np.ndarray:
    """Ambient occlusion (0..1): places lower than their surroundings."""
    return np.clip((blur(height, radius * height.shape[0]) - height) * gain, 0, 1)


def fog(img: np.ndarray, depth: np.ndarray, color: str, curve: float = FOG[0], sky: float = FOG[1], amount: float = FOG[2]) -> np.ndarray:
    """Atmospheric perspective: farther = closer to the air color. The sky (end of the depth range) is left alone."""
    far = 1 - depth
    w = far ** curve * (1 - np.clip((far - sky) / (1 - sky), 0, 1)) * amount
    return img * (1 - w) + bgr(color) * w


def dof(img: np.ndarray, depth: np.ndarray, focus: float, strength: float = DOF[0], zone: float = DOF[1]) -> np.ndarray:
    """Depth of field: blurrier the farther the depth is from `focus`. Set focus to the character's depth to keep
    the character sharp while far background and the near foreground soften."""
    if not strength:
        return img
    coc = np.clip((np.abs(depth - focus) - zone) / max(1 - zone, 1e-4) * 1.6, 0, 1)   # circle-of-confusion size 0..1
    half, full = blur(img, strength * img.shape[0] * 0.5), blur(img, strength * img.shape[0])
    near = np.clip(coc * 2, 0, 1)
    return (img * (1 - near) + half * near) * (1 - np.clip(coc * 2 - 1, 0, 1)) + full * np.clip(coc * 2 - 1, 0, 1)


def stage(bg: np.ndarray, depth: np.ndarray, look: str, focus: float | None = None, lit: np.ndarray | None = None) -> np.ndarray:
    """Background (0..1 BGR) + depth -> background with cast shadows, ambient occlusion, fog (and depth of field).
    `focus` = depth to keep sharp. `lit` = an externally computed light map (1 = lit, 0 = shadow) replacing the ray-marched shadow."""
    L = LOOKS[look]
    dark = 1 - bgr(L["para"])                                             # shadows use the look's shadow color, not black
    out = bg * (1 - (cast_shadow(depth, L["light"]) if lit is None else 1 - lit) * CAST[3] * dark)
    out = out * (1 - ambient(depth) * AO[2] * dark)
    out = fog(out, depth, L["high"])
    return out if focus is None else dof(out, depth, focus)


def light_char(c: np.ndarray, a: np.ndarray, look: str, amount: float = SHADE[2]) -> np.ndarray:
    """Character (0..1 BGR, alpha): multiply the side facing away from the light by the look's shadow color."""
    L = LOOKS[look]
    dark = (1 - shade(normals(inflate(a)), L["light"])) * a
    return c * (1 - dark * amount * (1 - bgr(L["para"])))


def planes(bg: np.ndarray, depth: np.ndarray, n: int = 3, reach: float = 0.03, feather: float = 0.012) -> list[np.ndarray]:
    """For multi-plane camera setups: split a background (BGR uint8) by depth into n BGRA uint8 layers. Layer 0 is the
    solid far layer; later layers keep only nearer content.
    Layer borders are of two kinds. Where depth breaks (an eave or back in front of the sky) the cut is crisp and the
    uncovered area is filled with surrounding color (`reach` = fill width). Across continuous surfaces (receding walls
    and floors) the cut is wide and soft and the picture is left as is, so seams stay invisible if layers drift apart."""
    h, w = bg.shape[:2]
    d = depth[..., 0]
    jump = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)) / 8 > 0.012   # where depth breaks
    jump = cv2.dilate(jump.astype(np.uint8), np.ones((5, 5), np.uint8))
    k3, r = np.ones((3, 3), np.uint8), max(2, round(reach * h))
    out, plate = [], bg
    cuts = [float(np.quantile(d, i / n)) for i in range(1, n)]            # depths that split the area into similar parts
    for i in range(n):
        if i == 0:
            alpha = np.ones((h, w), np.float32)
        else:
            near = (d > cuts[i - 1]).astype(np.uint8)
            hard = cv2.dilate((cv2.dilate(near, k3) - cv2.erode(near, k3)) & jump, np.ones((2 * r + 1, 2 * r + 1), np.uint8))   # around broken borders
            mix = cv2.GaussianBlur(hard.astype(np.float32), (0, 0), 3)
            alpha = cv2.GaussianBlur(near.astype(np.float32), (0, 0), 1) * mix + cv2.GaussianBlur(near.astype(np.float32), (0, 0), feather * h) * (1 - mix)
            # Fill the area this layer used to cover (inside the broken border) in the layers below; otherwise that spot
            # would still show this layer's color and look doubled. Only far pixels contribute, so near colors do not bleed in.
            hole = cv2.GaussianBlur(cv2.dilate(near & hard, k3, iterations=2).astype(np.float32), (0, 0), 1)[..., None]
            far = (1 - cv2.dilate(near, k3, iterations=2)).astype(np.float32)[..., None]
            weight = np.maximum(cv2.GaussianBlur(far, (0, 0), r * 0.7), 1e-4)[..., None]
            for j, o in enumerate(out):
                fill = cv2.GaussianBlur(o[..., :3] * far, (0, 0), r * 0.7) / weight
                out[j] = np.dstack([_u8((o[..., :3] * (1 - hole) + fill * hole) / 255), o[..., 3]])
        out.append(np.dstack([plate, _u8(alpha)]))
    return out


def glow_mask(bg: np.ndarray, threshold: float = 0.7) -> np.ndarray:
    """White image keeping only the bright areas (BGRA uint8, alpha = brightness): input for a light-shaft effect in an engine or compositor."""
    lum = (bg.astype(np.float32) / 255) @ np.float32([0.114, 0.587, 0.299])
    return np.dstack([np.full(bg.shape, 255, np.uint8), _u8((lum - threshold) / (1 - threshold))])


def load_depth(path: str) -> np.ndarray:
    """Read a grayscale depth PNG (8 or 16 bit) as float32 (h, w, 1) in 0..1; brighter = nearer."""
    d = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise ValueError(f"could not read depth map: {path}")
    d = d.astype(np.float32) / (65535 if d.dtype == np.uint16 else 255)
    return (d if d.ndim == 2 else d[..., 0])[..., None]


def _u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def render(bg: np.ndarray, depth: np.ndarray, char: np.ndarray | None = None, at: tuple[float, float] = (0.5, 1.0),
           height: float = 0.85, look: str = "noon", lit: np.ndarray | None = None, char_shadow: np.ndarray | None = None, **kw) -> np.ndarray:
    """Background (BGR uint8) + depth + character (BGRA uint8) -> one frame with 3D-style lighting and compositing.
    Extra keyword arguments go to `anime_composite.composite`.
    `lit` / `char_shadow` = externally computed light maps (1 = lit, 0 = shadow) for the background and the character;
    when given they replace the ray-marched shadow and the squashed foot shadow."""
    depth = cv2.resize(depth, bg.shape[1::-1], interpolation=cv2.INTER_AREA)[..., None]
    foot = depth[min(int(at[1] * bg.shape[0]), bg.shape[0] - 1), min(int(at[0] * bg.shape[1]), bg.shape[1] - 1), 0]
    size = bg.shape[1::-1]
    staged = stage(bg.astype(np.float32) / 255, depth, look, float(foot) if char is not None else None,     # focus on the character's depth
                   None if lit is None else cv2.resize(lit, size, interpolation=cv2.INTER_AREA)[..., None])
    kw = {**LIGHT, **kw}
    if char_shadow is not None:
        dark = (1 - cv2.resize(char_shadow, size, interpolation=cv2.INTER_AREA)[..., None]) * SHADOW3D
        staged, kw["ground"] = staged * (1 - dark * (1 - bgr(LOOKS[look]["para"]))), 0.0
    lit = _u8(staged)
    if char is not None:
        a = char[..., 3:].astype(np.float32) / 255
        char = np.dstack([_u8(light_char(char[..., :3].astype(np.float32) / 255, a, look)), char[..., 3]])
    return composite(lit, char, at, height, look, **kw)


def sheet(bg: np.ndarray, depth: np.ndarray, char: np.ndarray | None, at: tuple[float, float], height: float, look: str, width: int = 960) -> np.ndarray:
    """Side by side: plain paste / compositing only / compositing + 3D-style lighting."""
    small = cv2.resize(bg, (width, round(bg.shape[0] * width / bg.shape[1])), interpolation=cv2.INTER_AREA)
    plain = small.astype(np.float32) / 255
    if char is not None:
        c, a = place(char, small.shape[:2], at, height)
        plain = plain * (1 - a) + c * a
    cells = [("plain", _u8(plain)), ("composite", composite(small, char, at, height, look)),
             ("composite + 3D light", render(small, depth, char, at, height, look))]
    for name, cell in cells:
        cv2.putText(cell, name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack([c for _, c in cells])
