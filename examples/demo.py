"""Render docs/demo.gif: six transitions between two generated gradient frames.

    python examples/demo.py [output.gif]

Frames are made with numpy and processed with npvfx/cv2; Pillow is used only to write the GIF.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from npvfx import transitions as T

W, H = 256, 144
FRAMES = 12      # frames per transition
HOLD = 3         # still frames before each transition


def gradient(c0, c1, c2):
    """Diagonal 3-color gradient (BGR) with a few circles so motion is easy to see."""
    u = (np.linspace(0, 1, W)[None, :] + np.linspace(0, 1, H)[:, None]) / 2
    stops = np.array([c0, c1, c2], np.float32)
    idx = np.clip(u * 2, 0, 1.999)
    i, f = idx.astype(int), (idx % 1)[..., None]
    img = stops[i] * (1 - f) + stops[i + 1] * f
    for k in range(4):
        cv2.circle(img, (40 + k * 60, 40 + 30 * (k % 2) + 30), 14, (255, 255, 255), -1, cv2.LINE_AA)
    return img.astype(np.uint8)


def label(img, text):
    out = img.copy()
    cv2.putText(out, text, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(out: str) -> None:
    a = gradient((120, 60, 20), (200, 120, 40), (90, 200, 250))      # blue to sky
    b = gradient((40, 20, 90), (60, 90, 230), (120, 230, 255))       # warm sunset
    demos = [("whip", lambda a, b, p: T.whip(a, b, p, "left")), ("zoom_through", T.zoom_through),
             ("spin", T.spin), ("iris", T.iris), ("glitch", T.glitch), ("blinds", T.blinds)]
    frames = []
    for i, (name, fn) in enumerate(demos):
        src, dst = (a, b) if i % 2 == 0 else (b, a)
        frames += [label(src, name)] * HOLD
        frames += [label(fn(src, dst, (k + 1) / FRAMES), name) for k in range(FRAMES)]
    imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=60, loop=0, optimize=True)
    print(out, f"{Path(out).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "demo.gif"))
