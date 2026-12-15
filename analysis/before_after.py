"""Builds assets/before-after.png: one generated frame, ungraded vs. npvfx.grade.apply(..., "teal_orange").
Run: python analysis/before_after.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from frames import frame_a
from npvfx import grade

def compose(before, after, cap_b, cap_a, out, W=1600, pad=30):
    """Two labelled panels (Before / After) with a wrapped caption under each, dark background."""
    pw = (W - 3 * pad) // 2
    f = lambda s: ImageFont.load_default(s)
    def wrap(t, font):
        lines, cur = [], ""
        for w in t.split():
            if font.getlength((cur + " " + w).strip()) > pw: lines.append(cur); cur = w
            else: cur = (cur + " " + w).strip()
        return "\n".join(lines + [cur])
    ims = []
    for im in (before, after):
        im = im.convert("RGB"); ims.append(im.resize((pw, round(im.height * pw / im.width)), Image.Resampling.LANCZOS))
    ph = max(i.height for i in ims)
    caps = [wrap(c, f(22)) for c in (cap_b, cap_a)]
    ch = max(c.count("\n") + 1 for c in caps) * 30
    can = Image.new("RGB", (W, pad + 56 + ph + 18 + ch + pad), (28, 30, 34)); d = ImageDraw.Draw(can)
    for i, (im, label, cap) in enumerate(zip(ims, ("Before", "After"), caps)):
        x = pad + i * (pw + pad)
        d.text((x, pad), label, font=f(34), fill=(240, 240, 240))
        can.paste(im, (x, pad + 56))
        d.multiline_text((x, pad + 56 + ph + 18), cap, font=f(22), fill=(175, 180, 190), spacing=6)
    can.save(out)


a = frame_a(960, 540)                                                     # BGR uint8, drawn in code
g = (grade.apply(a.astype(np.float32) / 255, "teal_orange") * 255).astype(np.uint8)
rgb = lambda f: Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
compose(rgb(a), rgb(g),
        "A generated frame (examples/frames.py) as it is: flat colour, no vignette, no grain.",
        "The same frame through npvfx.grade.apply(frame, 'teal_orange'): split-tone colour grade, vignette and light film grain, plain numpy and OpenCV.",
        ROOT / "assets" / "before-after.png")
