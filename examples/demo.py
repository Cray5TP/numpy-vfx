"""Render assets/demo.gif: all 10 transitions at once, as an animated contact sheet over two generated frames.

    python examples/demo.py [output.gif]

Needs ffmpeg on PATH for the GIF palette (frames are made with numpy/OpenCV, Pillow draws the labels).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from frames import frame_a, frame_b
from npvfx import transitions as T

NAMES = ["whip", "zoom_through", "spin", "iris", "flood", "wipe", "blur_dissolve", "glitch", "blinds", "leak"]
TW, TH, GAP, LBL, COLS = 224, 126, 12, 26, 5      # tile size, gap, label height, columns
HOLD, MOVE, FPS = 9, 22, 15                       # still frames, transition frames
BG, FG = (11, 12, 14), (156, 156, 156)


def main(out: Path) -> None:
    a, b = frame_a(TW, TH), frame_b(TW, TH)
    rows = -(-len(NAMES) // COLS)
    W, H = COLS * TW + (COLS + 1) * GAP, rows * (TH + LBL) + (rows + 1) * GAP
    font = ImageFont.load_default(13)
    sheet0 = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(sheet0)
    for i, n in enumerate(NAMES):
        x, y = GAP + (i % COLS) * (TW + GAP), GAP + (i // COLS) * (TH + LBL + GAP)
        d.text((x, y + TH + 5), f"transitions.{n}", font=font, fill=FG)
    pos = [(GAP + (i % COLS) * (TW + GAP), GAP + (i // COLS) * (TH + LBL + GAP)) for i in range(len(NAMES))]
    ps = [0.0] * HOLD + [T.ease((k + 1) / MOVE) for k in range(MOVE)]
    seq = [(a, b, p) for p in ps] + [(b, a, p) for p in ps]
    with tempfile.TemporaryDirectory() as tmp:
        for f, (src, dst, p) in enumerate(seq):
            im = sheet0.copy()
            for n, (x, y) in zip(NAMES, pos):
                tile = getattr(T, n)(src, dst, p)
                im.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x, y))
            im.save(f"{tmp}/f{f:04d}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png", "-vf",
                        "split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                        "-loop", "0", str(out)], check=True)
    print(out.name, f"{W}x{H}", f"{out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "assets" / "demo.gif")
