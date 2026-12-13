"""Two generated test frames (BGR uint8) for the demo and the benchmark. No image files, everything is drawn in code."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _vgrad(w, h, stops):
    """Vertical gradient through RGB stops [(pos, (r, g, b)), ...]."""
    y = np.linspace(0, 1, h)
    pos = [p for p, _ in stops]
    cols = np.stack([np.interp(y, pos, [c[i] for _, c in stops]) for i in range(3)], -1)
    return np.repeat(cols[:, None, :], w, 1).astype(np.float32)


def _text(img, s, xy, size, fill):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text(xy, s, font=ImageFont.load_default(size), fill=fill, anchor="mm")
    return np.asarray(im)


def frame_a(w, h):
    """Dusk: warm sky, sun, three ridge lines."""
    img = _vgrad(w, h, [(0, (38, 22, 84)), (0.5, (214, 66, 108)), (0.78, (255, 168, 70))])
    cv2.circle(img, (int(w * .5), int(h * .56)), int(h * .17), (255, 236, 190), -1, cv2.LINE_AA)
    x = np.linspace(0, 1, w)
    for k, (base, col) in enumerate([(.62, (96, 40, 96)), (.72, (60, 26, 78)), (.84, (26, 14, 50))]):
        ridge = (base + .06 * np.sin(x * (7 + 4 * k) + k) + .03 * np.sin(x * (19 + 5 * k))) * h
        mask = np.arange(h)[:, None] >= ridge[None, :]
        img[mask] = col
    img = cv2.GaussianBlur(img, (0, 0), 0.6).clip(0, 255).astype(np.uint8)
    return _text(img, "DUSK", (w // 2, int(h * .2)), int(h * .16), (255, 244, 224))[..., ::-1].copy()


def frame_b(w, h):
    """Tide: cool teal field, rings and a bar grid."""
    img = _vgrad(w, h, [(0, (6, 28, 56)), (.6, (14, 110, 130)), (1, (120, 220, 200))])
    cx, cy = int(w * .5), int(h * .5)
    for r in range(1, 7):
        cv2.circle(img, (cx, cy), int(h * .08 * r), (210, 255, 240), max(1, h // 270), cv2.LINE_AA)
    n = 16
    for i in range(n):
        bh = int(h * (.08 + .22 * abs(np.sin(i * .9))))
        x0 = int(w * (.06 + .88 * i / n))
        cv2.rectangle(img, (x0, h - bh - int(h * .06)), (x0 + int(w * .88 / n * .7), h - int(h * .06)), (40, 190, 170), -1)
    img = img.clip(0, 255).astype(np.uint8)
    return _text(img, "TIDE", (w // 2, int(h * .2)), int(h * .16), (236, 255, 250))[..., ::-1].copy()
