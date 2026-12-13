"""Find faces in photos and video and pixelate them automatically.

    from npvfx.face_blur import blur_image, blur_video
    blur_image("in.jpg", "out.jpg", model_path="face_detection_yunet_2023mar.onnx", check="debug.jpg")
    blur_video("in.mp4", "out.mp4", model_path="face_detection_yunet_2023mar.onnx")      # needs ffmpeg on PATH

Model: OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`), run by OpenCV's built-in FaceDetectorYN on the CPU.
It is NOT bundled. Download it from https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
(check the license file in that folder; the opencv_zoo repository itself is Apache-2.0) and pass its path as `model_path`.

Tuned to miss as little as possible: several scales (640 / 1280 / 2560) plus horizontal flip are merged, score >= 0.5,
boxes are padded by 25%, and video keeps the previous boxes for a few frames after a miss.
YuNet is a frontal-face detector, so full profiles, bowed heads and blurry faces under ~15 px can be missed. Always
check the result by eye (`check=` draws the boxes) and add missed regions by hand through `extra`, a list of (x, y, w, h).
Nothing here is a guarantee of anonymization.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .anime_composite import read, write

SCORE = 0.5
PAD = 0.25            # how much each box is grown on every side
SIDES = (640, 1280, 2560)  # long-side sizes tried and merged (the original size too if it is larger)
VIDEO_SIDES = (640, 1280)  # video runs per frame, so only two sizes
BLOCKS = 8            # number of mosaic cells across the face width
HOLD = 8              # video: frames to keep the last box after a miss
STRIDE = 2            # video: detect every N frames (HOLD covers the gaps)


def detector(model_path: str) -> cv2.FaceDetectorYN:
    """Create the YuNet detector from an .onnx file."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"YuNet model not found: {model_path} (see the module docstring for the download link)")
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), SCORE, 0.3, 5000)


def faces(det: cv2.FaceDetectorYN, img: np.ndarray, sides=SIDES) -> list[tuple[int, int, int, int]]:
    """Face boxes (x, y, w, h). YuNet is size-sensitive (big faces need shrinking, small ones enlarging),
    so run several scales plus a mirrored copy and merge with NMS."""
    h, w = img.shape[:2]
    targets = set(sides) | ({max(h, w)} if max(h, w) > max(sides) else set())
    boxes, scores = [], []
    for side in sorted(targets):
        k = side / max(h, w)
        src = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        sw = src.shape[1]
        det.setInputSize((sw, src.shape[0]))
        for flip in (False, True):
            _, found = det.detect(cv2.flip(src, 1) if flip else src)
            for f in [] if found is None else found:
                x = sw - f[0] - f[2] if flip else f[0]
                boxes.append([int(x / k), int(f[1] / k), int(f[2] / k), int(f[3] / k)])
                scores.append(float(f[-1]))
    keep = cv2.dnn.NMSBoxes(boxes, scores, SCORE, 0.3) if boxes else []
    return [(boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3]) for i in np.array(keep).flatten()]


def mosaic(img: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Pixelate a box (x, y, w, h), grown by PAD, in place."""
    x, y, bw, bh = box
    h, w = img.shape[:2]
    x0, y0 = max(0, int(x - bw * PAD)), max(0, int(y - bh * PAD))
    x1, y1 = min(w, int(x + bw * (1 + PAD))), min(h, int(y + bh * (1 + PAD)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = img[y0:y1, x0:x1]
    n = max(2, BLOCKS)
    small = cv2.resize(roi, (n, max(2, round(n * (y1 - y0) / (x1 - x0)))), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def blur_image(src: str, dst: str, model_path: str, check: str | None = None, extra=()) -> int:
    """Pixelate faces in an image file. `check` writes a copy with red boxes; `extra` = manual (x, y, w, h) boxes. Returns the box count."""
    img = read(src)
    boxes = faces(detector(model_path), img) + list(extra)
    if check:
        dbg = img.copy()
        for x, y, bw, bh in boxes:
            cv2.rectangle(dbg, (x, y), (x + bw, y + bh), (0, 0, 255), max(2, img.shape[1] // 400))
        write(check, dbg)
    for b in boxes:
        mosaic(img, b)
    write(dst, img)
    return len(boxes)


def blur_video(src: str, dst: str, model_path: str, extra=()) -> int:
    """Pixelate faces in a video, keeping the source audio (ffmpeg required). `extra` boxes apply to every frame. Returns the frame count."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"could not open video: {src}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
         "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", dst],
        stdin=subprocess.PIPE)
    det, recent, frames = detector(model_path), [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        found = faces(det, frame, VIDEO_SIDES) if frames % STRIDE == 0 else []
        # cover this frame's boxes plus those of the last HOLD frames (avoids flicker and misses)
        recent = [(b, HOLD) for b in found] + [(b, t - 1) for b, t in recent if t > 1]
        for b in [b for b, _ in recent] + list(extra):
            mosaic(frame, b)
        ff.stdin.write(frame.tobytes())
        frames += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    return frames
